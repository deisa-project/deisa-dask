#!/usr/bin/env bash
#
# Ingest the Influx line-protocol file written by Influx -- the
# restricted-supercomputer path: nothing but a plain file is produced during the
# run, and this script replays it into InfluxDB afterwards.
#
#   INFLUX_TOKEN=<token> ./ingest-influx.sh deisa-metrics.inp
#
# Environment:
#   INFLUX_URL     InfluxDB base URL           (default http://localhost:8086)
#   INFLUX_ORG     organization                (default deisa)
#   INFLUX_BUCKET  bucket / database           (default deisa)
#   INFLUX_TOKEN   API token                   (required)
#
# The measurement (the export key) and the `array` / `callback` / `timestep`
# tags land in InfluxDB unchanged, so the bundled dashboard's user-metric panels
# work against InfluxDB too -- point Grafana's InfluxDB (Flux) datasource at the
# bucket and query, e.g.:
#
#   from(bucket: "deisa")
#     |> range(start: -1h)
#     |> filter(fn: (r) => r._measurement == "temperature_sum")

set -u

FILE="${1:-${DEISA_EXAMPLE_INFLUX_PATH:-deisa-metrics.inp}}"
INFLUX_URL="${INFLUX_URL:-http://localhost:8086}"
INFLUX_ORG="${INFLUX_ORG:-deisa}"
INFLUX_BUCKET="${INFLUX_BUCKET:-deisa}"

if [ ! -f "$FILE" ]; then
    echo "no such file: $FILE" >&2
    exit 1
fi
if [ -z "${INFLUX_TOKEN:-}" ]; then
    echo "INFLUX_TOKEN is not set" >&2
    exit 2
fi
if ! command -v influx > /dev/null 2>&1; then
    echo "the influx CLI is not installed (https://docs.influxdata.com/influxdb/)" >&2
    exit 3
fi

set -x
influx write \
    --host "$INFLUX_URL" \
    --org "$INFLUX_ORG" \
    --bucket "$INFLUX_BUCKET" \
    --token "$INFLUX_TOKEN" \
    --file "$FILE"
