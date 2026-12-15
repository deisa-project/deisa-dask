#!/usr/bin/env bash
#
# Local launcher for the Grafana export example: a Dask scheduler, one worker,
# the analysis process (which owns the metric exporter) and the 4-rank MPI
# simulation, in that order.
#
#   ./launch.sh                          # Prometheus backend, /metrics on :9100
#   DEISA_EXAMPLE_EXPORT=influx ./launch.sh
#   DEISA_EXAMPLE_EXPORT=none ./launch.sh
#
# Extra arguments are forwarded to analysis.py, e.g.
#
#   ./launch.sh --stop-patience 999      # detector cannot fire: run to DEISA_EXAMPLE_TIMESTEPS
#
# For the dashboards, start the stack first (Prometheus + Grafana, both
# provisioned, host networking): `docker compose up -d` or `podman-compose up -d`,
# then open http://localhost:3000.
#
# Teardown is ordered, and only the Dask services are ever interrupted. The
# analysis decides when the workflow is done: when the temperature window mean
# stabilizes it sends `stop` through the feedback queue, the simulation breaks
# out of its bounded loop and closes its bridges, and the analysis's
# execute_callbacks() then returns on its own once it has drained what is left
# and flushed the exporter. So both are simply waited for. The worker and the
# scheduler come after the analysis -- closing its client stalls once the
# scheduler it talks to is gone (see analysis.py) -- as SIGINT with a bounded
# wait (SERVICE_TIMEOUT seconds) and SIGKILL as the last resort, so a wedged
# service cannot hang the launcher.
#
# This mirrors example/getting-started/launch.sh; see README.md for the
# environment-specific variants (user cluster, restricted supercomputer).

set -u

export DEISA_DASK_SCHEDULER_ADDRESS="tcp://localhost:8786"
export DEISA_EXAMPLE_EXPORT="${DEISA_EXAMPLE_EXPORT:-prometheus}"
export DEISA_EXAMPLE_EXPORT_PORT="${DEISA_EXAMPLE_EXPORT_PORT:-9100}"
export DEISA_EXAMPLE_INFLUX_PATH="${DEISA_EXAMPLE_INFLUX_PATH:-deisa-metrics.inp}"
export DEISA_EXAMPLE_TIMESTEPS="${DEISA_EXAMPLE_TIMESTEPS:-60}"

# Seconds a Dask service gets to stop after its SIGINT before it is SIGKILLed.
SERVICE_TIMEOUT=30

# wait_with_timeout PID TIMEOUT
#
# Polls until PID is gone, at most TIMEOUT seconds; returns 1 on timeout. ``kill -0`` is enough (``wait`` stays out
# of the loop) because bash reaps its own background children as soon as they die, so the PID leaves the process
# table right away -- the ``wait`` afterwards only collects the status bash already recorded.
wait_with_timeout() {
    local pid="$1" timeout="$2" waited=0
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$waited" -ge "$timeout" ]; then
            return 1
        fi
        sleep 1
        waited=$((waited + 1))
    done
    wait "$pid" 2>/dev/null
    return 0
}

# stop_service PID LABEL
#
# SIGINT, give it SERVICE_TIMEOUT seconds, SIGKILL whatever is still there. Returns 1 when the process had to be
# killed, 0 when it shut down on its own.
stop_service() {
    local pid="$1" label="$2"
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null
        echo "[launch] $label had already exited"
        return 0
    fi
    echo "[launch] SIGINT $label (PID $pid)"
    kill -INT "$pid" 2>/dev/null
    if wait_with_timeout "$pid" "$SERVICE_TIMEOUT"; then
        echo "[launch] $label stopped"
        return 0
    fi
    echo "[launch] $label still running after ${SERVICE_TIMEOUT}s, SIGKILL (PID $pid)"
    kill -9 "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    return 1
}

mpirun -np 1 dask scheduler --scheduler-file scheduler.json --protocol tcp --host localhost --port '8786' &
scheduler_pid=$!

sleep 5

# The worker's dashboard port is also its /metrics port, which is what
# prometheus.yml scrapes — pin it: distributed >= 2024 defaults the worker
# dashboard to :0 (an OS-assigned port), so without this the dask-workers job
# never lands and the worker-origin panels show "No data". (The scheduler's
# dashboard does default to :8787, so its line needs no explicit address.)
mpirun -np 1 dask worker --scheduler-file scheduler.json --nthreads 2 --dashboard-address :8788 &
worker_pid=$!

sleep 2

mpirun -np 1 python3 analysis.py "$@" &
analysis_pid=$!

mpirun -np 4 python3 simulation.py &
simulation_pid=$!

# The simulation runs either to DEISA_EXAMPLE_TIMESTEPS or until the analysis' feedback stops it at a timestep of its
# choosing; in both cases it exits by itself after closing the bridges. No kill, no signal.
echo "[launch] waiting for the simulation to finish"
wait "$simulation_pid"

# The bridges are closed, so execute_callbacks() returns once the queued callbacks are drained and the exporter is
# flushed. Still waited for with the worker and the scheduler up: that is what its client close needs.
echo "[launch] simulation done; waiting for the analysis to drain (worker and scheduler still up)"
wait "$analysis_pid"

worker_status=0
scheduler_status=0
stop_service "$worker_pid" "worker" || worker_status=1
stop_service "$scheduler_pid" "scheduler" || scheduler_status=1

echo "[launch] launcher is done."
if [ "$worker_status" -ne 0 ] || [ "$scheduler_status" -ne 0 ]; then
    echo "[launch] warning: at least one Dask service had to be SIGKILLed" >&2
fi
if [ "$DEISA_EXAMPLE_EXPORT" = "influx" ]; then
    echo "Influx line protocol written to: $DEISA_EXAMPLE_INFLUX_PATH (ingest with ./ingest-influx.sh)"
fi
