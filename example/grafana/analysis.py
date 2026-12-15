"""Analysis side of the Grafana export example.

Two ordinary Deisa callbacks reduce the incoming fields and publish their
results through :meth:`Deisa.export`:

- ``temperature_callback`` is registered on a sliding window of
  ``WINDOW`` timesteps (``Window("temperature", WINDOW)``), so each invocation
  receives the last ``WINDOW`` delivered frames, oldest first. It exports a
  per-frame ``temperature_sum`` sample for the newest frame, and a
  ``temperature_window_mean`` sample for the mean over *every* frame in the
  received window, explicitly attributed to the window's newest timestep. A
  value spanning t-2..t must not be reported under a timestep Deisa guessed:
  the caller states it (here t, the newest one).
- ``pressure_callback`` exports ``pressure_sum`` and ``pressure_max`` for the
  latest timestep.

The two callbacks also show the two Deisa delivery paths: ``pressure_callback``
keeps the default ``precompute=True``, so its reductions run on the bridges and
only partials travel to Dask; ``temperature_callback`` reads *every* frame of
its window, which the precompute analyzer cannot model (it models a window read
as ``window[-1]`` and refuses a loop over the window at registration time), so
it is registered with ``precompute=False`` and takes the full-chunk path.

Everything else on the dashboard (timesteps, lag, callback duration and
exceptions, chunks received) is recorded by Deisa itself. Dask scheduler/worker
metrics are scraped straight from Dask's own ``/metrics`` endpoints, not
re-exposed here.

Export is transparent to the callbacks: with ``--export none`` the same analysis
runs unmodified, ``deisa.export`` is inert and nothing listens for samples.

The analysis also owns the end of the run. ``temperature_callback`` watches the
window mean and, once it has stopped moving, sends ``stop`` back to the
simulation with ``deisa.set``; the simulation's bounded loop stays as a safety
net for a run that never stabilizes.

Usage::

    # self-contained: start a LocalCluster in this process, then run the
    # simulation against the address printed below (see README.md)
    python analysis.py --export prometheus --export-port 9100

    # attach to a scheduler started by launch.sh instead
    DEISA_DASK_SCHEDULER_ADDRESS=tcp://localhost:8786 python analysis.py
"""

import argparse
import os
import sys
import threading

from deisa.core import Window

from deisa.dask import Deisa
from deisa.dask.export import Influx, Prometheus

DEFAULT_PROMETHEUS_PORT = 9100
DEFAULT_INFLUX_PATH = "deisa-metrics.inp"
# Sliding-window size of the temperature callback: one callback invocation then sees the last three frames.
WINDOW = 3
# End-of-run detector: the window mean counts as stable once its per-step relative change drops below
# STOP_FRACTION times the *largest* relative change seen so far -- "the field has stopped moving at a tenth of its
# initial rate" -- for STOP_PATIENCE consecutive *full-window* steps. The reference is relative, so the detector is
# scale-free and needs no per-envelope calibration: the cooling-hotspot simulation rises for the first two thirds
# of the run and its window-mean step change shrinks until the peak turnaround, whatever the envelope length. On
# the default 60-timestep envelope the first full-window deltas are ~1.74%/step and the approach to the peak
# (t=45) falls to 0.165%/step (t=43) and 0.095%/step (t=44), so with fraction 0.1 (threshold 0.174%) it fires at
# t=44. On a 1000-timestep envelope every early step is already ~0.116%, so an absolute delta calibrated for 60
# steps fires immediately (t=4, the bug this semantics replaces); fraction 0.1 rides that tiny initial slope and
# fires at t=698, at that envelope's own turnaround (peak t=741).
STOP_FRACTION = 0.1
STOP_PATIENCE = 2


class StabilityMonitor:
    """Self-scaling end-of-run detector for a rising-then-turning series of full-window means.

    Feed every *full-window* mean to :meth:`update`. The monitor tracks the largest per-step relative change it
    has seen so far and declares the series stable once the current change falls below
    ``fraction`` times that maximum for ``patience`` consecutive steps -- "the field has stopped moving at
    ``fraction`` of its initial rate". Because the reference is relative, one setting works at any envelope
    length: a long envelope has tiny initial deltas, so the threshold rides them down to *its* turnaround instead
    of firing as soon as the absolute change is small.

    Comparisons only start with the second mean, and the patience counter only counts once two comparisons have
    established a maximum to compare against (a single sample is not a maximum). Dask runs callbacks on its thread
    pool, so successive invocations of one callback can overlap and finish out of order: passing the ``timestep``
    keeps "consecutive" literal (a gap re-seeds instead of measuring a change across it, a stale sample is
    dropped) and a lock keeps the state consistent when they do overlap.
    """

    def __init__(self, fraction: float = STOP_FRACTION, patience: int = STOP_PATIENCE):
        """
        - ``:param fraction:`` Relative change, as a fraction of the largest one seen, below which the series
          counts as stable.
        - ``:param patience:`` Consecutive stable steps required before :meth:`update` reports the stop.
        """
        self.fraction = fraction
        self.patience = patience
        self.previous_mean = None
        self.previous_timestep = None
        self.max_relative_change = None
        self.stable_steps = 0
        self.comparisons = 0
        self.fired = False
        # The three values the fire-time log line reports, captured under the lock: reading them off the live
        # attributes after ``update()`` returns would let a concurrent invocation change them in between.
        self._fire_snapshot = None
        self._lock = threading.Lock()

    def update(self, window_mean: float, timestep=None):
        """Feed one full-window mean and return the stability decision.

        - ``:param window_mean:`` Mean of the field over a full ``WINDOW``-frame window.
        - ``:param timestep:`` Timestep the mean belongs to, when the caller has one. With it, only consecutive
          timesteps are compared: a gap re-seeds the comparison and a sample older than the last one seen is
          dropped, so a callback invocation that finishes late cannot measure a change across two steps.
        - ``:return:`` ``(relative_change, should_stop)``: ``relative_change`` is ``None`` when no comparison was
          made (first mean, gap, stale sample); ``should_stop`` becomes ``True`` on exactly one call, the one that
          completes the patience count.
        """
        with self._lock:
            if self.previous_mean is None:
                self.previous_mean = float(window_mean)
                self.previous_timestep = timestep
                return None, False

            if timestep is not None and self.previous_timestep is not None:
                if timestep <= self.previous_timestep:
                    # A later timestep already ran (callbacks execute on threads): a stale sample is not a step.
                    return None, False
                if timestep != self.previous_timestep + 1:
                    # Nothing comparable in between: re-seed rather than compare across the gap. A gap breaks
                    # "consecutive" exactly like a spike does, so the patience counter starts over -- otherwise a
                    # fire could rest on fewer measured steps than the count (and the log line) claims.
                    self.previous_mean = float(window_mean)
                    self.previous_timestep = timestep
                    self.stable_steps = 0
                    return None, False

            relative_change = abs(window_mean - self.previous_mean) / abs(self.previous_mean)
            self.previous_mean = float(window_mean)
            if timestep is not None:
                self.previous_timestep = timestep
            self.comparisons += 1
            if self.max_relative_change is None or relative_change > self.max_relative_change:
                self.max_relative_change = relative_change

            if self.comparisons >= 2 and relative_change < self.fraction * self.max_relative_change:
                self.stable_steps += 1
            else:
                self.stable_steps = 0

            if self.stable_steps >= self.patience and not self.fired:
                self.fired = True
                self._fire_snapshot = (relative_change, self.max_relative_change, self.stable_steps)
                return relative_change, True
            return relative_change, False

    @property
    def fire_snapshot(self):
        """The three values the fire-time log line reports.

        - ``:return:`` ``(relative_change, max_relative_change, stable_steps)`` as they were inside the lock on
          the firing :meth:`update` call.
        - ``:raises RuntimeError:`` If the monitor has not fired: there is no fire-time state to report yet.
        """
        if self._fire_snapshot is None:
            raise RuntimeError("the monitor has not fired")
        return self._fire_snapshot


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the example's command line.

    - ``:param argv:`` Argument list to parse; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--export",
        choices=("prometheus", "influx", "none"),
        default=os.getenv("DEISA_EXAMPLE_EXPORT", "prometheus"),
        help="metric backend (default: $DEISA_EXAMPLE_EXPORT or 'prometheus')",
    )
    parser.add_argument(
        "--export-port",
        type=int,
        default=int(os.getenv("DEISA_EXAMPLE_EXPORT_PORT", DEFAULT_PROMETHEUS_PORT)),
        help=f"Prometheus bind port of this analysis process (default: {DEFAULT_PROMETHEUS_PORT})",
    )
    parser.add_argument(
        "--export-path",
        default=os.getenv("DEISA_EXAMPLE_INFLUX_PATH", DEFAULT_INFLUX_PATH),
        help=f"Influx line-protocol file (default: {DEFAULT_INFLUX_PATH})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="number of Dask workers when this process starts its own LocalCluster (default: 2)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8787,
        help="Dask dashboard port of the LocalCluster this process starts (default: 8787)",
    )
    parser.add_argument(
        "--no-local-cluster",
        action="store_true",
        help="never start a LocalCluster: require DEISA_DASK_SCHEDULER_ADDRESS to point at a running scheduler",
    )
    parser.add_argument(
        "--stop-fraction",
        type=float,
        default=STOP_FRACTION,
        help=(
            "the window mean counts as stable once its relative change falls below this fraction of the largest "
            f"relative change seen so far (default: {STOP_FRACTION}, i.e. a tenth of the initial rate)"
        ),
    )
    parser.add_argument(
        "--stop-patience",
        type=int,
        default=STOP_PATIENCE,
        help=(
            "consecutive stable full-window steps before ``stop`` is sent to the simulation "
            f"(default: {STOP_PATIENCE}; large values disable the early exit)"
        ),
    )
    return parser.parse_args(argv)


def start_local_cluster(args: argparse.Namespace):
    """Start a LocalCluster in this process and point Deisa at it.

    The address is exported through ``DEISA_DASK_SCHEDULER_ADDRESS`` *before*
    ``Deisa()`` is built, so the bridge of a simulation started afterwards picks
    up the same scheduler. Nothing here is specific to metric export; it only
    makes the example runnable without a separate scheduler process.

    - ``:param args:`` Parsed command line (``workers``, ``dashboard_port``).
    - ``:return:`` The started ``LocalCluster`` (keep it alive for the run).
    """
    from distributed import LocalCluster

    cluster = LocalCluster(
        n_workers=args.workers,
        threads_per_worker=2,
        processes=True,
        host="127.0.0.1",
        scheduler_port=0,
        dashboard_address=f":{args.dashboard_port}",
    )
    os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = cluster.scheduler_address
    print(f"[analysis] started a LocalCluster: {cluster}", flush=True)
    print(f"[analysis] Dask dashboard: http://127.0.0.1:{args.dashboard_port}", flush=True)
    print(
        "[analysis] start the simulation with: "
        f"DEISA_DASK_SCHEDULER_ADDRESS={cluster.scheduler_address} mpirun -np 4 python simulation.py",
        flush=True,
    )
    return cluster


def build_deisa(args: argparse.Namespace) -> Deisa:
    """Build the ``Deisa`` client with the metric backend selected on the command line.

    The backend is configured on its own constructor: ``Deisa`` only takes the built exporter.

    - ``:param args:`` Parsed command line (``export``, ``export_port``, ``export_path``).
    """
    if args.export == "prometheus":
        return Deisa(export=Prometheus(host="0.0.0.0", port=args.export_port))
    if args.export == "influx":
        # ``flush_every=1`` keeps the example's ILP file readable while it runs (tail -f). It is a latency knob:
        # every received event then writes and flushes the buffer, so a production run should use the default (16)
        # or more.
        return Deisa(export=Influx(path=args.export_path, flush_every=1))
    return Deisa()


def register_callbacks(deisa: Deisa, args: argparse.Namespace) -> None:
    """Register the two example callbacks and stream their results.

    - ``:param deisa:`` The analysis client the callbacks are registered on.
    - ``:param args:`` Parsed command line (``stop_fraction``, ``stop_patience`` for the end-of-run detector).
    """

    # End-of-run detector, local to this analysis process: it tracks the largest per-step relative change of the
    # *full-window* mean and reports the stop once the change stays below a fraction of it for long enough.
    monitor = StabilityMonitor(fraction=args.stop_fraction, patience=args.stop_patience)

    # ``Window("temperature", WINDOW)``: each invocation receives the last WINDOW frames of ``temperature``, oldest
    # first (one frame for the first two timesteps, then a full window). ``precompute=False``: the callback reduces
    # every frame of the window, which the precompute analyzer does not model -- it models a window read as
    # ``window[-1]`` and refuses a loop over the window at registration time -- so it takes the full-chunk path.
    @deisa.register(Window("temperature", WINDOW), precompute=False)
    def temperature_callback(temperatures):
        # One sum per frame in the window, oldest first. Only the newest frame is new: the older ones were already
        # exported by an earlier invocation, so they are reduced here for the window mean and not re-exported.
        frame_sums = [float(frame.sum().compute()) for frame in temperatures]
        latest = temperatures[-1]

        # Per-frame sample, stamped with the frame it was computed from.
        deisa.export("temperature_sum", frame_sums[-1], timestep=latest.timestep)

        # True window aggregate: the mean of the field over the whole received window. Frames all have the same
        # number of cells, so averaging the per-frame sums gives the window mean of the field. A value spanning
        # several timesteps is stamped with the timestep the caller says it belongs to (here the newest one).
        window_mean = sum(frame_sums) / len(frame_sums) / latest.size
        deisa.export("temperature_window_mean", window_mean, timestep=latest.timestep)
        print(
            f"[analysis] temperature t={latest.timestep} sum={frame_sums[-1]:.3f} "
            f"window_mean({len(frame_sums)} frames)={window_mean:.4f}",
            flush=True,
        )

        # End-of-run decision: the analysis decides when the workflow is done, not the simulation's loop counter.
        # Only full windows are comparable -- the mean of two frames is a different quantity from the mean of three --
        # so the ramp-up invocations are never fed to the monitor.
        if len(frame_sums) == WINDOW:
            # The timestep goes with the mean: the callback runs on Dask's thread pool, so an invocation can finish
            # after the next one started, and only consecutive timesteps may be compared.
            _, should_stop = monitor.update(window_mean, timestep=latest.timestep)
            if should_stop:
                # Feedback, not a signal: the simulation polls ``stop`` after every send, breaks out of its
                # bounded loop and closes the bridges, which is what unblocks ``execute_callbacks()`` below. The
                # analysis stays in that call on purpose: draining the remaining callbacks is its job.
                deisa.set("stop", True, timestep=latest.timestep)
                # The line reports the values ``update()`` snapshotted under its lock: the live attributes may
                # already have moved on if another callback thread is inside ``update()`` right now, and a torn
                # line could claim an inequality that does not hold for the max it prints.
                fired_change, fired_max, fired_steps = monitor.fire_snapshot
                print(
                    f"[analysis] window mean stabilized \u2014 sending stop at t={latest.timestep} "
                    f"(relative change {fired_change:.3%} < {monitor.fraction:g}\u00d7max "
                    f"{fired_max:.3%} for {fired_steps} full-window steps)",
                    flush=True,
                )

    # Default window size (1) and the default ``precompute=True``: the reductions run on the bridges, so only their
    # partials reach Dask.
    @deisa.register("pressure")
    def pressure_callback(pressures):
        latest = pressures[-1]
        total = float(latest.sum().compute())
        maximum = float(latest.max().compute())
        deisa.export("pressure_sum", total, timestep=latest.timestep)
        deisa.export("pressure_max", maximum, timestep=latest.timestep)
        print(f"[analysis] pressure t={latest.timestep} sum={total:.3f} max={maximum:.3f}", flush=True)


def main(argv=None) -> int:
    """Run the analysis until the simulation closes.

    - ``:param argv:`` Argument list to parse; defaults to ``sys.argv[1:]``.
    """
    args = parse_args(argv)

    cluster = None
    deisa = None
    if not os.getenv("DEISA_DASK_SCHEDULER_ADDRESS") and not args.no_local_cluster:
        cluster = start_local_cluster(args)
    elif not os.getenv("DEISA_DASK_SCHEDULER_ADDRESS"):
        print(
            "[analysis] DEISA_DASK_SCHEDULER_ADDRESS is not set and --no-local-cluster was given",
            file=sys.stderr,
            flush=True,
        )
        return 2

    try:
        # May raise: a misconfigured exporter fails fast here, by design.
        deisa = build_deisa(args)
        print(f"[analysis] metric export: {args.export}", flush=True)
        if args.export == "prometheus":
            print(f"[analysis] scrape http://127.0.0.1:{args.export_port}/metrics", flush=True)
        register_callbacks(deisa, args)
        deisa.execute_callbacks()
    finally:
        # Close the client *before* the cluster it talks to: Deisa has no public
        # close(), so its client is only released in __del__, i.e. after this
        # point, and closing a client whose scheduler is already gone stalls.
        if deisa is not None:
            deisa.client.close()
        if cluster is not None:
            cluster.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
