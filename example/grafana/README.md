# Grafana export example

In situ metrics from a Deisa run, on a Grafana dashboard. This example streams
per-timestep reduction results out of a 4-rank MPI simulation and shows them next
to the built-in Deisa metrics (timesteps, lag, callback duration/exceptions,
chunks and bytes received) and Dask's own scheduler/worker metrics.

The complete API documentation is the [Metrics & Grafana](../../site/content/docs/metrics.md)
page; this README is the hands-on version.

## What runs

```
example/grafana/
├── simulation.py                 # 4 MPI ranks, 2 arrays (temperature, pressure), N timesteps
├── analysis.py                   # callbacks + deisa.export(...); owns the exporter
├── launch.sh                     # scheduler + worker + analysis + simulation
├── prometheus.yml                # scrapes localhost:8787 (scheduler), :8788 (worker), :9100 (deisa)
├── docker-compose.yml            # Prometheus + Grafana, both provisioned, host networking
├── ingest-influx.sh              # post-run ILP file -> InfluxDB (offline environments)
└── grafana/
    ├── provisioning/datasources/prometheus.yml
    ├── provisioning/dashboards/deisa.yml
    └── dashboards/deisa.json     # the bundled dashboard (18 panels)
```

The analysis registers two ordinary callbacks:

- `temperature_callback` is registered on `Window("temperature", 3)`, so every
  invocation receives the last three frames: it exports `temperature_sum` for
  the newest frame plus `temperature_window_mean`, the mean of the field over the
  whole received window, reported under the timestep the user explicitly chose.
- `pressure_callback` exports `pressure_sum` and `pressure_max`.

The run ends by an analysis decision, not by the loop counter: once the
temperature window mean has stopped moving — its per-step relative change has
fallen below `--stop-fraction` (default `0.1`, a tenth) of the *largest* change
seen so far, for `--stop-patience` consecutive full-window steps —
`temperature_callback` sends `deisa.set("stop", True, ...)`, the simulation sees
it at its next timestep, breaks and closes the bridges, and
`execute_callbacks()` returns as soon as they are gone, so the analysis drains
and the exporter flushes on its own. The bounded `for` loop
(`DEISA_EXAMPLE_TIMESTEPS`) stays as the safety net for a run that never
stabilizes.

The reference is relative, so the detector is self-scaling: "the field has
stopped moving at a tenth of its initial rate" fires at the turnaround of
whatever envelope you run, with no recalibration. On the default 60-timestep
envelope that is ~35 s end to end (it fires at t=44, one step before the window
mean peaks at t=45) or ~37 s for all 60 timesteps with
`./launch.sh --stop-patience 999`. On a 1000-timestep envelope it fires at
t≈698 — that envelope's own turnaround, which peaks at t=741 — instead of
tripping on the tiny 0.116%-per-step early slope. Most of either figure is the
launcher's fixed startup: the step loop adds only ~0.13-0.14 s per timestep, so
size `DEISA_EXAMPLE_TIMESTEPS` for the wall time you want (~60 s of stepping is
~400-450 steps; 1000 steps is ~2.5 min).

The window size is a *registration* parameter, not a callback one:
`@deisa.register(Window("temperature", 3))` hands the callback the last three
frames (fewer while the run ramps up; the default is a single frame), and the
callback states which timestep a window-wide value belongs to. The two latency
panels are not redundant either: **callback duration** is the analysis's own
execution time, **timestep lag** is the arrival-to-completion wall time
including queueing — they coincide only while the analysis keeps up, and the gap
between them is exactly the backlog.

Everything else is automatic: Deisa records its built-in metrics on the same
store, and Prometheus scrapes Dask's own `/metrics` endpoints directly.

## Quick start: Prometheus + Prometheus/Grafana containers

Requirements: `mpirun` (OpenMPI or MPICH), the `deisa-dask[metrics]` extra
(`pip install "deisa-dask[metrics]"`), and Docker **or** Podman for the two
containers. Nothing else — no DNS daemon, no plugins.

```bash
# 1. Prometheus + Grafana, provisioned from ./prometheus.yml and ./grafana/
docker compose up -d
#    ...or, with Podman:
podman-compose up -d            # or: podman compose up -d

# 2. scheduler + worker + analysis (export=prometheus) + simulation
./launch.sh

# 3. dashboard: http://localhost:3000  ->  "deisa-dask — in situ metrics"
#    scrape target status:   http://localhost:9090/targets
#    raw metrics:            curl http://localhost:9100/metrics | grep deisa_
```

Prometheus and Grafana are disposable (`docker compose down`, or
`podman-compose down`); the dashboard is loaded from
`grafana/dashboards/deisa.json`, so edit that file rather than the provisioned
copy in the Grafana volume.

### Why host networking (Docker vs Podman)

Both services in `docker-compose.yml` use `network_mode: host`. That makes the
stack engine-agnostic: the containers share the host's network namespace, so
Prometheus scrapes `localhost:8787/8788/9100` and Grafana reaches Prometheus on
`http://localhost:9090` by plain loopback.

The alternative — an ordinary bridge network and addressing containers by name
(`http://prometheus:9090`) — is a Docker freebie. Podman only resolves container
names through `aardvark-dns`, and when that daemon is missing or unhappy the run
dies with `lookup prometheus on 10.89.0.1:53: server misbehaving`. Host
networking needs no DNS at all.

Consequences:

- ports 3000 and 9090 must be free on the host (the containers bind them
  directly, which is also why there are no `ports:` mappings);
- this is Linux semantics. Docker Desktop on macOS/Windows maps `host` to a
  different mechanism (recent versions share the VM's network with the host, but
  `localhost` from inside the container is still not the host); on those
  platforms run Prometheus/Grafana natively, or use a bridge network and aim the
  scrape jobs at Docker Desktop's host-gateway address instead of `localhost`
  (the [Metrics & Grafana](../../site/content/docs/metrics.md) page spells out
  that fallback).

### "permission denied" on a bind-mounted file

`prom/prometheus` runs as `nobody`, Grafana as uid 472, so the mounted files have
to be world-readable. Git stores them 100644 but does not track the read bits, so
a corporate `umask 027` checkout can produce 0640 files the container cannot read:
run `chmod -R a+rX example/grafana/`. Docker and Podman behave identically. The
`,Z` on the three mounts is unrelated to this — it relabels for SELinux hosts
(Fedora) and is a no-op on Ubuntu.

### Without any container engine

Run Prometheus and Grafana yourself, then:

- point Prometheus at the same three targets — the shipped `prometheus.yml` is
  already `localhost:8787`, `localhost:8788` and `localhost:9100`;
- add a Prometheus datasource of type `prometheus` at `http://localhost:9090` and
  import `grafana/dashboards/deisa.json` as a dashboard.

## InfluxDB variant (file backend)

`Influx` needs no extra dependency and no network access: samples are
appended as Influx line protocol to a file, and ingested after the run.

```bash
DEISA_EXAMPLE_EXPORT=influx ./launch.sh
grep -aE '^temperature_(sum|window_mean)' deisa-metrics.inp
# temperature_sum,timestep=0,array=temperature,callback=temperature_callback value=31039.7768078808 1796035646475497728
# temperature_sum,timestep=1,array=temperature,callback=temperature_callback value=33782.75031181994 1796035646868899584
# temperature_sum,timestep=2,array=temperature,callback=temperature_callback value=35887.0821406299 1796035646947659008
# temperature_window_mean,timestep=2,array=temperature,callback=temperature_callback value=8.195768982774304 1796035646947757824
# temperature_window_mean,timestep=11,array=temperature,callback=temperature_callback value=9.421649637147635 1796035648105840896

INFLUX_TOKEN=<token> ./ingest-influx.sh deisa-metrics.inp
```

Then add an InfluxDB (Flux) datasource in Grafana, pointing at the bucket. The
measurement is the export key; `array`, `callback` and `timestep` are tags.

## One process, no separate scheduler (used for the smoke test)

`analysis.py` starts its own `LocalCluster` when `DEISA_DASK_SCHEDULER_ADDRESS`
is not set, prints the address, and waits for the simulation:

```bash
python analysis.py --export prometheus --export-port 9100
# [analysis] start the simulation with:
#   DEISA_DASK_SCHEDULER_ADDRESS=tcp://127.0.0.1:PORT mpirun -np 4 python simulation.py
```

in another terminal:

```bash
DEISA_DASK_SCHEDULER_ADDRESS=tcp://127.0.0.1:PORT mpirun -np 4 python simulation.py
```

Use `--no-local-cluster` to forbid that fallback (e.g. on a batch system where
the scheduler is started separately), and `--export none` to run the same
analysis with export disabled (`deisa.export` is then inert).

## Environment knobs

| Variable | Default | Meaning |
|---|---|---|
| `DEISA_EXAMPLE_EXPORT` | `prometheus` | `prometheus`, `influx` or `none` |
| `DEISA_EXAMPLE_EXPORT_PORT` | `9100` | Prometheus bind port of the analysis process |
| `DEISA_EXAMPLE_INFLUX_PATH` | `deisa-metrics.inp` | Influx line-protocol file |
| `DEISA_EXAMPLE_TIMESTEPS` | `60` | upper bound of the simulation's timestep loop (the detector normally stops it earlier) |
| `DEISA_DASK_SCHEDULER_ADDRESS` | unset | scheduler address or scheduler file; unset starts a `LocalCluster` |

## What the dashboard shows

| Panel | Metric |
|---|---|
| Simulation timestep per array | `deisa_timestep{array}` |
| Timestep lag (arrival → completion, queueing included) | `deisa_timestep_lag_seconds{array,callback}` |
| Callback exceptions | `deisa_callback_exceptions_total{callback}` |
| Callback duration (execution only) | `deisa_callback_duration_seconds{array,callback}` |
| Chunks received | `deisa_chunks_received_total{array}` |
| Bytes received | `deisa_chunks_received_bytes_total{array}` |
| temperature sum (per frame) | `temperature_sum` |
| temperature mean (window) | `temperature_window_mean` |
| pressure sum / max (per frame) | `{__name__=~"pressure_.*"}` |
| Dask workers / clients / task groups | `dask_scheduler_workers`, `dask_scheduler_clients`, `dask_scheduler_task_groups` |
| Dask tasks by state | `sum by (state) (dask_scheduler_tasks)` |
| Dask worker memory | `dask_worker_memory_bytes` |

The `dask_*` panels are the queries from the community
[dashboard #11522](https://grafana.com/grafana/dashboards/11522), pointed at the
same endpoints. Dask's metrics are documented, not re-exposed by deisa-dask;
worker series disappear when workers die — that is Dask's behaviour, not a bug.

## This example is not part of the test suite

It needs MPI processes, a Dask cluster and (optionally) containers, so it is
verified manually, not by `pytest`. Keep it that way: the test suite budget is
for deterministic unit tests.
