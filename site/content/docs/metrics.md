---
title: Metrics & Grafana
weight: 2
tags:
  - Docs
  - Guide
  - Observability
prev: /docs/getting-started
---

deisa-dask can export metrics from a running in situ analysis to Grafana. Two
kinds of metrics are involved:

- **Built-in metrics** recorded by the Deisa client itself: the simulation clock
  it observes (latest timestep per array), how far the analysis lags behind, how
  long callbacks take, how many chunks/bytes arrive, and how many callbacks
  raised.
- **User metrics** exported from inside analysis callbacks with
  `deisa.export(key, value, timestep=...)` — one number per key and timestep.

Dask's own scheduler/worker metrics (`dask_*`) are *not* re-exposed by
deisa-dask. They are scraped directly from Dask's `/metrics` endpoints; see
[Dask metrics](#dask-scheduler-and-worker-metrics) below.

## Installation

The Prometheus backend renders through `prometheus_client`, an optional extra:

```bash
pip install "deisa-dask[metrics]"
```

The InfluxDB line-protocol backend (`Influx`) needs no extra
dependency: it writes a plain text file.

## Enabling export

Export is configured on the `Deisa` client by passing an already-built backend
instance, and is **fully inert by default** — no thread, no store, no
per-sample overhead:

```python
from deisa.dask import Deisa
from deisa.dask.export import Influx, Prometheus

deisa = Deisa()  # export off (default)
deisa = Deisa(export=Prometheus())  # 0.0.0.0, OS-chosen port
deisa = Deisa(export=Prometheus(port=9100))  # fixed port
deisa = Deisa(export=Prometheus(host="0.0.0.0", port=9100))
deisa = Deisa(export=Influx())  # ./deisa-metrics.inp, flush_every=16
deisa = Deisa(export=Influx(path="/scratch/run17/deisa.inp", flush_every=64))
```

Rules worth knowing:

- **One active exporter per client.** Fan-out to several backends is not
  supported yet (it can be added later without breaking this API).
- **`export=` takes an exporter instance; `None` disables export.** There is no
  string backend name and there are no `export_*` tuning kwargs on `Deisa`:
  every option is a constructor parameter of the backend, so a misspelled one is
  a `TypeError` right there, and `Deisa(export="prometheus")` raises `TypeError`
  with a corrective example instead of being silently accepted.
- `Prometheus(host=..., port=...)` — `host` defaults to `0.0.0.0` (reachable
  from a head-node scrape), `port` to `0` (the OS picks a free port at start;
  read it back as `exporter.port`).
- `Influx(path=..., flush_every=...)` — `path` defaults to
  `./deisa-metrics.inp`, `flush_every` to 16.
- `flush_every` is a **latency knob**, not just a batching one: the
  buffer is flushed by whichever thread writes the record that fills it, and
  the built-in metrics are written on the event loop that dispatches callbacks,
  so `flush_every=1` (what `example/grafana/analysis.py` uses for a
  responsive dashboard) means up to three `write()`+`flush()` per received
  event. On a large cluster prefer the default (16) or a few dozen.
- `start()` may raise — an unwritable path, a port already in use or a missing
  `prometheus_client` fails **at configuration time**, in the `Deisa`
  constructor, not hours into a simulation.
- Once started, a backend never kills the analysis: a write failure is logged
  and the run continues.

## The `deisa.export` API

Call it from inside a callback:

```python
from deisa.core.types import Window


@deisa.register("temperature")
def callback(temperatures):
    latest = temperatures[-1]
    # One sample per received timestep, stamped with that timestep.
    deisa.export("temperature_sum", latest.sum().compute(), timestep=latest.timestep)
```

Signature: `deisa.export(key, value, *, timestep)`.

- **`key`** — metric name matching `[a-zA-Z_][a-zA-Z0-9_]*`. That subset is a
  legal Prometheus metric name *and* a legal Influx measurement, so no escaping
  happens downstream. Anything else raises `ValueError` with a corrective
  example.
- **`value`** — a real scalar: `int`, `float`, `bool` or a numpy scalar,
  coerced to `float`. Arrays (including 0-d arrays), lists, strings, complex
  numbers and objects raise `TypeError`; reduce first (`latest.sum().compute()`,
  not `latest`).
- **`timestep`** — **required and keyword-only**, an `int`. Deisa never stamps
  a sample implicitly: a window mean over t-2..t belongs to a timestep *you*
  choose, and silently labelling it `t` would produce a plausible-looking,
  wrong time series. Pass the timestep the value belongs to (usually
  `arr.timestep`).

Behaviour:

- Samples are stored keyed by `(key, timestep)`; a duplicate in the same cycle
  is last-write-wins (debug log). Out-of-order timesteps are stored as-is — the
  InfluxDB sink keeps its point timestamp, so a rewritten sample overwrites the
  same point instead of adding a second one; Prometheus is pull-based and only
  ever shows the newest value per series.
- Memory is bounded, not proportional to the run length: the store keeps the
  1024 newest timesteps (older ones are dropped as new ones arrive) plus the
  newest value per series (`key` + `callback`/`array` labels), and a Prometheus
  scrape renders that per-series view — one gauge update per series, whatever
  the number of timesteps already written. Use the Influx file backend if you
  need the full history.
- Every user sample is auto-tagged with the running `callback` and the
  triggering `array`, so dashboards can group by callback without the callback
  doing anything.
- Validation errors (`ValueError`/`TypeError`) are user bugs and fail fast at
  the call site. Backend write failures are logged and degraded.
- With export disabled, `deisa.export` is a no-op that does not even validate
  its arguments, so analysis code can call it unconditionally.

Typical pattern for a value spanning several timesteps — register a sliding
window instead of keeping the history yourself. `deisa.register(Window(name,
size))` makes every invocation receive the last `size` frames, oldest first:

```python
from deisa.core import Window


@deisa.register(Window("temperature", 3))
def callback(temperatures):
    # temperatures holds the last three frames (fewer while the run ramps up):
    # the window size is a registration parameter, the callback just consumes it.
    latest = temperatures[-1]
    value = float(latest.sum().compute())
    deisa.export("temperature_sum", value, timestep=latest.timestep)

    frame_sums = [float(frame.sum().compute()) for frame in temperatures]
    # The mean spans the last three timesteps: state which one it belongs to.
    deisa.export(
        "temperature_window_mean", sum(frame_sums) / len(frame_sums) / latest.size, timestep=latest.timestep
    )
```

A callback that reduces *every* frame of its window cannot use the precompute
analyzer (it models a window read as `window[-1]` and refuses a loop over the
window at registration time): register it with `precompute=False` and it takes
the full-chunk path, as `example/grafana/analysis.py` does.

## Built-in metrics

Recorded client-side, in the same store as user metrics. No user code and no
bridge/simulation change:

| Metric | Labels | Meaning |
|---|---|---|
| `deisa_timestep` | `array` | latest timestep received per array |
| `deisa_timestep_lag_seconds` | `array`, `callback` | wall time from that timestep's arrival to callback completion (one sample per `(array, timestep)`, even when the next timestep arrives first) |
| `deisa_chunks_received_total` | `array` | cumulative chunks received |
| `deisa_chunks_received_bytes_total` | `array` | cumulative bytes received |
| `deisa_callback_duration_seconds` | `array`, `callback` | per-callback duration |
| `deisa_callback_exceptions_total` | `array`, `callback` | cumulative callback exceptions |

`deisa_timestep_lag_seconds` and `deisa_callback_duration_seconds` are **not**
redundant: duration covers the callback body only, lag covers arrival →
completion including the queueing in front of the callback — they agree while
the analysis keeps up and diverge exactly when it falls behind.

Cardinality rule for everything (built-in and user): label by array / callback /
stage — never by cell, chunk position or task id.

## Run environments

The backend follows from where the run happens.

### 1. Local machine — full stack

Everything on one host: the Dask scheduler and workers, the analysis (and thus
the exporter), the simulation, plus Prometheus and Grafana containers.

```bash
docker compose up -d          # example/grafana/docker-compose.yml: Prometheus + Grafana, provisioned
# or, equivalently, with Podman:
podman-compose up -d          # or: podman compose up -d
./launch.sh                   # export=prometheus, /metrics on :9100
# Grafana: http://localhost:3000, dashboard "deisa-dask — in situ metrics"
```

Both services use `network_mode: host`, so the containers share the host's
network namespace and Prometheus scrapes the three jobs of
`example/grafana/prometheus.yml` over plain loopback — `localhost:8787`
(scheduler dashboard port), `localhost:8788` (worker dashboard port, which is
also its `/metrics`) and `localhost:9100` (the Deisa client exporter), the same
addresses the host-side `launch.sh` binds. Grafana's provisioned datasource
points at `http://localhost:9090` for the same reason.

Host networking is what makes the stack work identically under Docker and Podman
with nothing extra installed: addressing a container by name (`http://prometheus:9090`)
is a Docker freebie, and under Podman it only works through `aardvark-dns` —
when that daemon is missing or failing the run dies with `lookup prometheus on
10.89.0.1:53: server misbehaving`. With `network_mode: host` nothing needs to be
resolved. The trade-off is that the containers bind the host's own ports 3000
and 9090 (hence no `ports:` mappings), and that the semantics are Linux ones:
Docker Desktop on macOS/Windows treats the `host` network driver differently, so
there run Prometheus/Grafana natively or fall back to a bridge network with
`host.docker.internal`.

If a container reports `permission denied` on a bind-mounted file, the host
checkout is not world-readable: `prom/prometheus` runs as `nobody`, Grafana as
uid 472, and git does not track the read bits, so a `umask 027` checkout leaves
the files at 0640. Run `chmod -R a+rX example/grafana/` — Docker and Podman
behave identically. The `,Z` on the three mounts is an SELinux relabel for Fedora
hosts, a no-op on Ubuntu.

### 2. User-controlled cluster — head-node scrape

The analysis process (and its exporter) runs on one node; Prometheus/Grafana run
on the head node or elsewhere with network access:

1. Start the analysis with `Deisa(export=Prometheus(port=9100))` (the
   default host is `0.0.0.0`, so the endpoint is reachable from outside the
   process).
2. Point a Prometheus job at `<analysis-node>:9100` for `deisa_*` and user
   metrics.
3. Point additional jobs at the Dask scheduler dashboard and each worker
   dashboard for `dask_*`.
4. With several concurrent runs, let the OS choose the port (default `port=0`)
   and read it back (`exporter.port`, logged at start) rather than fixing one
   port per run.

If the analysis nodes are not reachable from the head node, run Prometheus next
to the analysis instead, or use the file backend below.

### 3. Restricted supercomputer — file backend

Compute nodes have no internet access and often no inbound connectivity. Run
with `Influx`: the analysis appends Influx line protocol to a file on
the parallel file system, and nothing else happens during the run.

```python
deisa = Deisa(export=Influx(path="/scratch/run17/deisa-metrics.inp", flush_every=64))
```

After the run, copy the file to the machine that runs InfluxDB and ingest it
(`example/grafana/ingest-influx.sh` wraps the same command, taking the token
from `$INFLUX_TOKEN`):

```bash
influx write --host http://localhost:8086 --org deisa --token "$INFLUX_TOKEN" \
    --bucket deisa --file deisa-metrics.inp
```

Grafana then reads the bucket through its native InfluxDB (Flux) datasource:
the export key becomes the measurement, and `array`, `callback` and `timestep`
become tags (the timestamp is the wall-clock record time, so ordering survives
the ingest). `example/grafana/ingest-influx.sh` wraps the command.

## Dask scheduler and worker metrics

Dask exposes its own metrics at `/metrics`: the scheduler on its dashboard port
(8787 by default), each worker on its dashboard port (8788 for the first).
deisa-dask **documents** these endpoints rather than proxying them — they are
Dask's contract, already covered by the community dashboard
[#11522](https://grafana.com/grafana/dashboards/11522), whose queries the
bundled dashboard reuses:

```promql
sum by (state) (dask_scheduler_tasks)
sum(dask_scheduler_workers)
dask_scheduler_task_groups
dask_worker_memory_bytes{type="managed"}
```

Install `prometheus_client` in the scheduler and worker environments too,
otherwise those endpoints answer with a "Prometheus metrics are not available"
message. **Worker series vanish when workers die** — expected behaviour of
Dask's collector, not a missing metric.

## The bundled dashboard and example

`example/grafana/` is a complete runnable example: a 4-rank MPI simulation, an
analysis with two exporting callbacks, a launcher, the Prometheus scrape config,
the Grafana provisioning and the dashboard JSON
(`example/grafana/grafana/dashboards/deisa.json`).

A run ends by analysis decision: when the temperature window mean stops moving,
`temperature_callback` sends `stop` back to the simulation with
`deisa.set("stop", True, timestep=...)`, the simulation breaks out of its bounded
loop and closes the bridges, and `execute_callbacks()` returns as soon as they
are gone — the analysis then drains and flushes the exporter. The
`DEISA_EXAMPLE_TIMESTEPS` loop bound stays as the safety net, and
`--stop-fraction` / `--stop-patience` tune the detector: it fires when the
window mean's per-step rate of change falls below `--stop-fraction` (default
`0.1`) of the largest change seen so far, for `--stop-patience` consecutive
full-window steps — "the field has stopped moving at a tenth of its initial
rate". The reference is relative, so one setting works at any run length and
fires at that envelope's turnaround: t=44 on the default 60-timestep envelope
(~35 s to the stop, or ~37 s for all 60 timesteps with `--stop-patience 999`),
t≈698 on `DEISA_EXAMPLE_TIMESTEPS=1000` (peak t=741). Most of either figure is
the launcher's fixed startup; the step loop costs ~0.13-0.14 s per timestep, so
size the envelope for the wall time you want (~60 s of stepping ≈ 400-450
steps, 1000 steps ≈ 2.5 min).

The dashboard has four sections:

- **Simulation flow** — timestep gauge per array, timestep lag, callback
  duration, callback exceptions, chunks and bytes received.
- **User metrics** — the example's `temperature_*` and `pressure_*` keys
  (adjust the name regex to your own export keys).
- **Dask** — workers, clients, task groups, tasks by state, worker memory.

Dashboard variables: the Prometheus datasource, a multi-select `array` and a
multi-select `callback`, both fed from label values.

To reuse the dashboard in your own deployment, import the JSON (Grafana >
Dashboards > Import) or copy the provisioning layout from
`example/grafana/grafana/`. Adjust the user-metric name regexes to your keys.

## Checklist

- `prometheus_client` installed in the analysis environment (Prometheus backend
  only — `deisa-dask[metrics]`).
- `prometheus_client` installed in the Dask scheduler/worker environments if you
  want the `dask_*` panels.
- The analysis process's exporter port reachable from Prometheus; backends
  default to `0.0.0.0`.
- `deisa.export` calls carry an explicit `timestep`; no implicit stamping.
- For offline runs: `Influx(path=...)` + post-run `influx write`, then a Grafana
  InfluxDB datasource.
