# =============================================================================
# Copyright (C) 2026 Commissariat a l'energie atomique et aux energies alternatives (CEA)
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the names of CEA, nor the names of the contributors may be used to
#   endorse or promote products derived from this software without specific
#   prior written  permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# =============================================================================
"""Tests for the metric export core.

Covers the ``Exporter`` contract (fail-fast ``start()``, log-and-degrade ``stop()``/``export()``), the
``SampleStore`` duplicate policy, both built-in backends end-to-end (ILP file / Prometheus scrape),
``Deisa.export`` validation and auto-tagging, and the built-in metrics recorded around a callback cycle.
No Dask cluster is needed: the Deisa-side tests drive the same client-side methods the topic handler uses.
"""

import asyncio
import contextlib
import logging
import re
import socket
import sys
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import dask.array as da
import numpy as np
import pytest
from deisa.core.types import Window
from utils import wait_for

from deisa.dask import Deisa
from deisa.dask.deisa import _payload_stats
from deisa.dask.export import Exporter, Influx, Prometheus, SampleStore
from deisa.dask.export.metrics import (
    EXPORT_CONTEXT,
    MAX_TRACKED_TIMESTEP_ARRIVALS,
    METRIC_BYTES_RECEIVED,
    METRIC_CALLBACK_DURATION,
    METRIC_CALLBACK_EXCEPTIONS,
    METRIC_CHUNKS_RECEIVED,
    METRIC_TIMESTEP,
    METRIC_TIMESTEP_LAG,
    coerce_timestep,
    coerce_value,
    validate_key,
)
from deisa.dask.export.store import DEFAULT_MAX_TIMESTEPS

META_A = {"a": {"global_shape": (8, 8), "chunk_shape": (4, 4)}}
META_AB = {
    "a": {"global_shape": (8, 8), "chunk_shape": (4, 4)},
    "b": {"global_shape": (8, 8), "chunk_shape": (4, 4)},
}

# <measurement>,<tag>=<value>... value=<float> <timestamp_ns>; tag values may carry backslash escapes.
ILP_LINE = re.compile(
    r"^(?P<measurement>[^ ,]+)(?P<tags>(?:,[^ ,=]+=(?:\\[ ,=]|[^ ,])*)*) value=(?P<value>\S+) (?P<ts>\d+)$"
)


def _unescape(text: str) -> str:
    """Undo ILP backslash escaping (``\\,`` -> ``,``, ``\\ `` -> `` ``, ...)."""
    return re.sub(r"\\(.)", r"\1", text)


def parse_ilp_lines(text: str) -> List[Dict[str, Any]]:
    """Parse an Influx line-protocol file into ``{"measurement", "tags", "value", "ts"}`` dicts.

    - ``:param text:`` The whole file content.
    """
    parsed = []
    for line in (raw for raw in text.splitlines() if raw.strip()):
        match = ILP_LINE.match(line)
        assert match is not None, f"not a valid ILP line: {line!r}"
        tags = {}
        for tag in match.group("tags").split(",")[1:]:
            key, _, value = tag.partition("=")
            tags[_unescape(key)] = _unescape(value)
        parsed.append(
            {
                "measurement": _unescape(match.group("measurement")),
                "tags": tags,
                "value": float(match.group("value")),
                "ts": int(match.group("ts")),
            }
        )
    return parsed


class _FakeClient:
    """Minimal client surface used by the Deisa-side export paths."""

    def __init__(self) -> None:
        self.subscribed: List[str] = []

    def subscribe_topic(self, name, handler):
        self.subscribed.append(name)

    def as_current(self):
        return contextlib.nullcontext()

    def close(self) -> None:
        pass


class _FakeHandshake:
    """Minimal handshake surface used by registration."""

    def __init__(self) -> None:
        self.branches: Dict[str, Any] = {}

    def set_task_branches(self, array_name, hints):
        self.branches[array_name] = hints


class _ExplodingExporter(Exporter):
    """Backend whose every hook fails, to lock the contract down."""

    def __init__(self, fail_start: bool = False) -> None:
        super().__init__()
        self.fail_start = fail_start
        self.start_calls = 0
        self.stop_calls = 0
        self.export_calls = 0

    def _start(self) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError("backend start failed")

    def _stop(self) -> None:
        self.stop_calls += 1
        raise RuntimeError("backend stop failed")

    def _export(self, samples) -> None:
        self.export_calls += 1
        raise RuntimeError("backend export failed")


def _make_deisa(exporter: Optional[Exporter] = None, metadata: Optional[Dict[str, Any]] = None) -> Deisa:
    """A Deisa instance with only the client-side surfaces the export tests need."""
    d = Deisa.__new__(Deisa)
    d.client = _FakeClient()
    d.handshake = _FakeHandshake()
    d.arrays_metadata = META_A if metadata is None else metadata
    d._callbacks = {}
    d._callbacks_by_array = {}
    d._topic_handlers = {}
    d._callback_reductions = {}
    d._callback_seq = 0
    d._branch_groups = {}
    d._tasks = set()
    d._execute_callbacks_called = False
    d._set_exporter(exporter)  # also starts it, like the constructor does
    return d


def _register(d: Deisa, callback, array_names=("a",), when: str = "AND", size: int = 1):
    parsed = [Window(name, size=size) for name in array_names]
    return d._register_callback_impl(callback, parsed, exception_handler=None, when=when, precompute=False)


def _run_one_callback(d: Deisa, callback_id, array_name: str = "a", timestep: int = 1, shape=(8, 8)) -> None:
    """Deliver one timestep to ``_process_callback`` and wait for the callback task it spawns."""

    async def _drive():
        d._process_callback(callback_id, d._callbacks[callback_id], array_name, da.zeros(shape, chunks=shape), timestep)
        for _ in range(1000):
            if not d._tasks:
                break
            await asyncio.sleep(0.005)
        pending = list(d._tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(_drive())


# --------------------------------------------------------------------------- exporter contract


class TestExporterContract:
    def test_start_may_raise_and_leaves_backend_unstarted(self):
        exporter = _ExplodingExporter(fail_start=True)
        with pytest.raises(RuntimeError, match="backend start failed"):
            exporter.start()
        assert exporter.started is False
        # A failed start must not make stop/export pretend the backend is live.
        exporter.stop()
        exporter.export(SampleStore())
        assert exporter.stop_calls == 0
        assert exporter.export_calls == 0

    def test_stop_and_export_log_and_degrade(self, caplog):
        exporter = _ExplodingExporter()
        exporter.start()
        with caplog.at_level(logging.ERROR, logger="deisa.dask.export.base"):
            exporter.export(SampleStore())  # must not raise
            exporter.stop()  # must not raise
        assert exporter.export_calls == 1
        assert exporter.stop_calls == 1
        assert "backend export failed" in caplog.text
        assert "backend stop failed" in caplog.text
        assert exporter.started is False

    def test_stop_is_idempotent_and_late_export_is_a_noop(self):
        exporter = _ExplodingExporter()
        exporter.start()
        assert exporter.start_calls == 1
        exporter.start()  # idempotent
        assert exporter.start_calls == 1
        exporter.stop()
        exporter.stop()
        assert exporter.stop_calls == 1
        exporter.export(SampleStore())
        assert exporter.export_calls == 0

    def test_influx_start_fails_fast_on_missing_directory(self, tmp_path):
        exporter = Influx(str(tmp_path / "missing" / "deisa.inp"))
        with pytest.raises(OSError):
            exporter.start()
        assert exporter.started is False

    def test_influx_rejects_non_positive_flush_every(self):
        with pytest.raises(ValueError, match="flush_every"):
            Influx("/tmp/whatever.inp", flush_every=0)

    def test_backends_are_exporters(self):
        # ``Deisa`` accepts an ``Exporter`` instance only; both public backends must satisfy that contract.
        assert issubclass(Influx, Exporter)
        assert issubclass(Prometheus, Exporter)


# --------------------------------------------------------------------------- sample store


class TestSampleStore:
    def test_last_write_wins_and_duplicate_is_logged(self, caplog):
        store = SampleStore()
        store.write("k", 1.0, timestep=1, tags={"array": "a"})
        with caplog.at_level(logging.DEBUG, logger="deisa.dask.export.store"):
            store.write("k", 2.0, timestep=1, tags={"array": "a"})
        assert len(store) == 1
        assert store.get("k", 1).value == 2.0
        assert store.duplicate_count == 1
        assert "duplicate sample" in caplog.text
        assert "last write wins" in caplog.text

    def test_distinct_timesteps_coexist(self):
        store = SampleStore()
        store.write("k", 1.0, timestep=1)
        store.write("k", 2.0, timestep=2)
        assert len(store) == 2
        assert [s.value for s in store.snapshot()] == [1.0, 2.0]

    def test_drain_returns_only_new_records(self):
        store = SampleStore()
        store.write("a", 1.0, timestep=1)
        store.write("b", 2.0, timestep=1)
        drained = store.drain()
        assert [s.key for s in drained] == ["a", "b"]
        assert store.pending() == 0
        assert store.drain() == []
        # A re-write after a drain is pending again, and the copy is kept for pull backends.
        store.write("a", 3.0, timestep=1)
        assert store.pending() == 1
        assert len(store) == 2
        assert store.get("a", 1).value == 3.0

    def test_drain_limit_keeps_the_rest_pending(self):
        store = SampleStore()
        for i in range(5):
            store.write(f"k{i}", float(i), timestep=1)
        assert len(store.drain(limit=2)) == 2
        assert store.pending() == 3

    def test_duplicate_keeps_the_original_record_timestamp(self):
        # Last-write-wins must hold at the sink too: InfluxDB overwrites a point only when the timestamp matches.
        store = SampleStore()
        first = store.write("k", 1.0, timestep=7)
        second = store.write("k", 2.0, timestep=7)
        assert second.value == 2.0
        assert second.timestamp == first.timestamp
        # The pending view holds the rewritten record (last value, original timestamp), not both.
        assert [(sample.value, sample.timestamp) for sample in store.drain()] == [(2.0, first.timestamp)]

    def test_an_explicit_timestamp_is_not_overwritten(self):
        store = SampleStore()
        store.write("k", 1.0, timestep=7, timestamp=100.0)
        sample = store.write("k", 2.0, timestep=7, timestamp=200.0)
        assert sample.timestamp == 200.0

    def test_latest_keeps_one_entry_per_series(self):
        store = SampleStore()
        for timestep in range(50):
            store.write("metric", float(timestep), timestep=timestep, tags={"array": "a"})
            store.write("metric", float(timestep), timestep=timestep, tags={"array": "b"})
            store.write("other", 1.0, timestep=timestep)
        latest = {(sample.key, sample.tags["array"] if sample.tags else "") for sample in store.latest()}
        assert latest == {("metric", "a"), ("metric", "b"), ("other", "")}
        values = {(sample.key, sample.tags.get("array", "")): sample.value for sample in store.latest()}
        assert values[("metric", "a")] == 49.0

    def test_history_is_capped_to_max_timesteps(self):
        store = SampleStore(max_timesteps=3)
        for timestep in range(10):
            store.write("metric", float(timestep), timestep=timestep)
        assert len(store) == 3
        assert {sample.timestep for sample in store.snapshot()} == {7, 8, 9}
        # The latest-per-series view is not pruned: pull backends still see the newest value.
        assert [sample.value for sample in store.latest()] == [9.0]

    def test_max_timesteps_must_be_positive(self):
        with pytest.raises(ValueError, match="max_timesteps"):
            SampleStore(max_timesteps=0)


# --------------------------------------------------------------------------- Deisa.export API


class TestDeisaExportApi:
    def test_inert_by_default(self):
        threads_before = threading.active_count()
        # A client built with export=None must be fully inert: no exporter, no store, no threads, and
        # Deisa.export() is a no-op that does not even validate its arguments.
        d = _make_deisa(None)
        assert d._exporter is None
        assert d._store is None
        assert threading.active_count() == threads_before
        d.export("not a valid key", object(), timestep=1)
        d.export("also-bad", [1, 2, 3], timestep="nope")
        assert d._store is None
        assert d._exporter is None
        assert threading.active_count() == threads_before

    def test_callback_path_is_inert_without_an_exporter(self):
        # Nit 7: with export=None the callback path must not touch the export context nor read the clock.
        completions = []
        d = _make_deisa(None)
        d._record_callback_completion = lambda *args, **kwargs: completions.append(args)
        callback_id = _register(d, lambda window: None)
        _run_one_callback(d, callback_id, "a", 1)
        assert completions == []
        assert EXPORT_CONTEXT.get() == (None, None)

    def test_callback_path_records_completion_when_exporting(self, tmp_path):
        # The guard must not disable the recording: with an exporter, the completion sample is written.
        d = _make_deisa(Influx(str(tmp_path / "deisa.inp"), flush_every=1))
        store = d._store
        assert store is not None
        try:
            d._on_timestep_received("a", 5, _chunk_entries(1))
            callback_id = _register(d, lambda window: None)
            _run_one_callback(d, callback_id, "a", 5)
            assert store.get(METRIC_CALLBACK_DURATION, 5) is not None
            assert store.get(METRIC_TIMESTEP_LAG, 5) is not None
        finally:
            d._stop_exporter()

    @pytest.mark.parametrize("key", ["1abc", "a-b", "a b", "", "a.b", "a,b", "temperature sum", "é"])
    def test_invalid_keys_raise_value_error(self, key):
        d = _make_deisa(Influx("/dev/null"))
        with pytest.raises(ValueError, match="invalid export key"):
            d.export(key, 1.0, timestep=1)
        d._stop_exporter()

    @pytest.mark.parametrize("key", [5, None, 1.5, b"bytes"])
    def test_non_string_keys_raise_value_error(self, key):
        d = _make_deisa(Influx("/dev/null"))
        with pytest.raises(ValueError, match="invalid export key"):
            d.export(key, 1.0, timestep=1)
        d._stop_exporter()

    @pytest.mark.parametrize(
        "value",
        [
            np.array([1.0, 2.0]),
            np.array(1.0),  # 0-d array: still an array, not a scalar
            [1.0],
            (1.0,),
            "1.0",
            None,
            object(),
            complex(1.0, 2.0),
            np.complex128(1.0 + 2.0j),  # must not be silently truncated to its real part
            np.str_("1"),  # must not be parsed into 1.0
        ],
    )
    def test_non_scalar_values_raise_type_error(self, value):
        d = _make_deisa(Influx("/dev/null"))
        with pytest.raises(TypeError, match="invalid export value"):
            d.export("ok_key", value, timestep=1)
        d._stop_exporter()

    @pytest.mark.parametrize(
        "value,expected",
        [(1, 1.0), (2.5, 2.5), (True, 1.0), (np.float32(0.5), 0.5), (np.int64(7), 7.0), (np.float64(1.25), 1.25)],
    )
    def test_scalar_values_are_coerced_to_float(self, value, expected):
        d = _make_deisa(Influx("/dev/null"))
        d.export("ok_key", value, timestep=4)
        sample = d._store.get("ok_key", 4)
        assert sample is not None
        assert sample.value == expected
        assert isinstance(sample.value, float)
        d._stop_exporter()

    @pytest.mark.parametrize("timestep", ["1", 1.0, None, True])
    def test_non_int_timestep_raises_type_error(self, timestep):
        d = _make_deisa(Influx("/dev/null"))
        with pytest.raises(TypeError, match="invalid export timestep"):
            d.export("ok_key", 1.0, timestep=timestep)
        d._stop_exporter()

    def test_timestep_is_required_keyword(self):
        d = _make_deisa(Influx("/dev/null"))
        with pytest.raises(TypeError):
            d.export("ok_key", 1.0)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            d.export("ok_key", 1.0, 3)  # type: ignore[misc]
        d._stop_exporter()

    def test_samples_are_auto_tagged_from_the_callback_context(self):
        d = _make_deisa(Influx("/dev/null"))
        token = EXPORT_CONTEXT.set(("my_callback", "temperature"))
        try:
            d.export("temperature_sum", 2.0, timestep=3)
        finally:
            EXPORT_CONTEXT.reset(token)
        sample = d._store.get("temperature_sum", 3)
        assert sample.tags == {"callback": "my_callback", "array": "temperature"}
        d._stop_exporter()

    def test_no_tags_outside_a_callback(self):
        d = _make_deisa(Influx("/dev/null"))
        d.export("standalone", 1.0, timestep=1)
        assert d._store.get("standalone", 1).tags == {}
        d._stop_exporter()

    def test_backend_failure_never_escapes_the_write_path(self, caplog):
        exporter = _ExplodingExporter()
        d = _make_deisa(exporter)
        with caplog.at_level(logging.ERROR):
            d.export("ok_key", 1.0, timestep=1)
        # The sample is still stored (the store is the source of truth) and the failure is logged.
        assert d._store.get("ok_key", 1) is not None
        assert "backend export failed" in caplog.text
        d._stop_exporter()

    def test_stop_detaches_the_exporter(self):
        d = _make_deisa(Influx("/dev/null"))
        d._stop_exporter()
        assert d._exporter is None
        d.export("after_stop", 1.0, timestep=1)  # inert again, no raise
        d._stop_exporter()  # idempotent


# --------------------------------------------------------------------------- Influx end-to-end


class TestInfluxEndToEnd:
    def test_lines_are_valid_and_batched(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=3))
        d.export("metric_one", 1.0, timestep=1)
        d.export("metric_two", 2.0, timestep=1)
        assert path.read_text() == ""  # still buffered
        d.export("metric_three", 3.0, timestep=1)
        lines = parse_ilp_lines(path.read_text())
        assert [line["measurement"] for line in lines] == ["metric_one", "metric_two", "metric_three"]
        assert [line["value"] for line in lines] == [1.0, 2.0, 3.0]
        assert all(line["tags"]["timestep"] == "1" for line in lines)
        assert all(line["ts"] > 0 for line in lines)

    def test_stop_flushes_the_pending_batch(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=16))
        d.export("metric_one", 1.0, timestep=7)
        assert path.read_text() == ""
        d._stop_exporter()
        lines = parse_ilp_lines(path.read_text())
        assert len(lines) == 1
        assert lines[0]["measurement"] == "metric_one"
        assert lines[0]["tags"]["timestep"] == "7"
        assert lines[0]["value"] == 1.0

    def test_tags_carry_callback_and_array(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=1))
        token = EXPORT_CONTEXT.set(("cb_temperature", "temperature"))
        try:
            d.export("temperature_sum", 4.5, timestep=2)
        finally:
            EXPORT_CONTEXT.reset(token)
        d._stop_exporter()
        (line,) = parse_ilp_lines(path.read_text())
        assert line["measurement"] == "temperature_sum"
        assert line["tags"] == {"array": "temperature", "callback": "cb_temperature", "timestep": "2"}
        assert line["value"] == 4.5

    def test_non_finite_values_are_skipped(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=1))
        d.export("finite", 1.0, timestep=1)
        d.export("infinite", float("inf"), timestep=1)
        d.export("nan", float("nan"), timestep=1)
        d._stop_exporter()
        assert [line["measurement"] for line in parse_ilp_lines(path.read_text())] == ["finite"]

    def test_tag_values_are_escaped(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"
        exporter = Influx(str(path), flush_every=1)
        exporter.start()
        store = SampleStore()
        store.write("metric", 1.0, timestep=1, tags={"array": "a b,c=d"})
        exporter.export(store)
        exporter.stop()
        raw = path.read_text()
        assert "array=a\\ b\\,c\\=d" in raw
        # The escaping survives a round trip through the parser's tag split.
        assert parse_ilp_lines(raw)[0]["tags"]["timestep"] == "1"

    def test_concurrent_writers_write_every_series_exactly_once(self, tmp_path):
        # Finding 1: Deisa calls export() from the callback threads and the event loop, so _export/_flush must be
        # serialized. Unsynchronized, a batch is written twice and a concurrently appended line is cleared unwritten
        # (2 threads x 16-batch x 6000 samples produced 6016 lines before the fix).
        path = tmp_path / "deisa-metrics.inp"
        exporter = Influx(str(path), flush_every=16)
        exporter.start()
        store = SampleStore(max_timesteps=None)
        n_threads, n_per_thread = 4, 400

        def worker(worker_id: int) -> None:
            for i in range(n_per_thread):
                store.write(f"metric_{worker_id}", float(i), timestep=i, tags={"array": "a"})
                exporter.export(store)

        threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        exporter.stop()

        lines = parse_ilp_lines(path.read_text())
        distinct = {(line["measurement"], line["tags"]["timestep"]) for line in lines}
        assert len(lines) == n_threads * n_per_thread
        assert len(distinct) == len(lines)
        assert exporter.lines_written == n_threads * n_per_thread

    def test_duplicate_rewrite_reaches_the_sink_as_one_point(self, tmp_path):
        # Finding 5: a duplicate (key, timestep) is re-emitted, but with the original timestamp, so InfluxDB
        # overwrites the point instead of keeping two conflicting values.
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=1))
        d.export("metric", 1.0, timestep=7)
        d.export("metric", 2.0, timestep=7)
        d._stop_exporter()
        lines = parse_ilp_lines(path.read_text())
        assert [line["value"] for line in lines] == [1.0, 2.0]
        assert len({line["ts"] for line in lines}) == 1


# --------------------------------------------------------------------------- Prometheus end-to-end


class TestPrometheusEndToEnd:
    @pytest.fixture()
    def exporter(self):
        pytest.importorskip("prometheus_client")
        exporter = Prometheus(host="127.0.0.1", port=0)
        exporter.start()
        yield exporter
        exporter.stop()

    def _scrape(self, exporter: Prometheus, path: str = "/metrics") -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{exporter.port}{path}", timeout=5) as response:
            return response.read().decode()

    def test_metrics_endpoint_renders_store_gauges(self, exporter):
        store = SampleStore()
        store.write(METRIC_TIMESTEP, 3.0, timestep=3, tags={"array": "temperature"})
        store.write("temperature_sum", 12.5, timestep=3, tags={"callback": "cb_temperature", "array": "temperature"})
        exporter.export(store)
        body = self._scrape(exporter)
        assert 'deisa_timestep{array="temperature",callback=""} 3.0' in body
        assert 'temperature_sum{array="temperature",callback="cb_temperature"} 12.5' in body

    def test_latest_value_wins_for_the_same_labels(self, exporter):
        store = SampleStore()
        store.write("metric", 1.0, timestep=1, tags={"array": "a"})
        exporter.export(store)
        assert 'metric{array="a",callback=""} 1.0' in self._scrape(exporter)
        store.write("metric", 9.0, timestep=2, tags={"array": "a"})
        exporter.export(store)
        body = self._scrape(exporter)
        assert 'metric{array="a",callback=""} 9.0' in body
        assert 'metric{array="a",callback=""} 1.0' not in body

    def test_callback_exceptions_zero_baseline_is_scrapable(self, exporter):
        # Same zero baseline through the pull backend: on a clean run the series exists at 0 (absent it would
        # render as "No data" in the panel).
        pytest.importorskip("prometheus_client")
        d = _make_deisa(exporter)
        callback_id = _register(d, lambda window: None)
        d._on_timestep_received("a", 1, _chunk_entries(1))
        _run_one_callback(d, callback_id, "a", 1)
        assert 'deisa_callback_exceptions_total{array="a",callback="<lambda>"} 0.0' in self._scrape(exporter)

    def test_unknown_path_is_404(self, exporter):
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            self._scrape(exporter, "/health")
        assert excinfo.value.code == 404

    def test_empty_store_still_serves_metrics(self, exporter):
        assert self._scrape(exporter).strip() == ""

    def test_render_does_not_walk_the_timestep_history(self, exporter, monkeypatch):
        # Finding 2: only the newest value per series is observable, so a scrape must cost one step per series.
        # 20 000 historical samples used to be re-rendered (86-134 ms per scrape) — snapshot() must not be used.
        store = SampleStore(max_timesteps=None)
        for timestep in range(20_000):
            store.write("metric", float(timestep), timestep=timestep, tags={"array": "a"})
        store.write("metric", 0.0, timestep=0, tags={"array": "b"})
        exporter.export(store)

        def _no_history_walk():
            raise AssertionError("render() must not walk the (key, timestep) history")

        monkeypatch.setattr(store, "snapshot", _no_history_walk)
        body = exporter.render().decode()
        rendered = [line for line in body.splitlines() if line.startswith("metric{")]
        assert len(rendered) == 2
        assert 'metric{array="a",callback=""} 19999.0' in body
        assert 'metric{array="b",callback=""} 0.0' in body
        # The HTTP path serves the same body.
        assert 'metric{array="a",callback=""} 19999.0' in self._scrape(exporter)

    def test_pull_export_does_not_accumulate_a_pending_view(self, exporter):
        store = SampleStore()
        for timestep in range(2000):
            store.write("metric", float(timestep), timestep=timestep, tags={"array": "a"})
            exporter.export(store)
        assert store.pending() == 0
        # The history is retained for diagnostics, but bounded by the store's retention, not by the run length.
        assert len(store) == DEFAULT_MAX_TIMESTEPS

    def test_concurrent_writers_and_scrapes(self, exporter):
        store = SampleStore()
        exporter.export(store)
        errors: List[BaseException] = []

        def writer(worker_id: int) -> None:
            try:
                for i in range(200):
                    store.write(f"metric_{worker_id}", float(i), timestep=i, tags={"array": "a"})
                    exporter.export(store)
            except BaseException as e:  # pragma: no cover - only on a regression
                errors.append(e)

        def scraper() -> None:
            try:
                for _ in range(50):
                    self._scrape(exporter)
            except BaseException as e:  # pragma: no cover - only on a regression
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(worker_id,)) for worker_id in range(3)]
        threads.append(threading.Thread(target=scraper))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert errors == []
        body = self._scrape(exporter)
        assert 'metric_0{array="a",callback=""} 199.0' in body
        assert 'metric_2{array="a",callback=""} 199.0' in body

    def test_occupied_port_fails_fast(self):
        pytest.importorskip("prometheus_client")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            port = blocker.getsockname()[1]
            exporter = Prometheus(host="127.0.0.1", port=port)
            with pytest.raises(OSError):
                exporter.start()
        assert exporter.started is False
        exporter.stop()  # a failed start leaves nothing to stop: no raise, no hang

    def test_missing_prometheus_client_reports_the_fix(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "prometheus_client", None)  # makes ``import prometheus_client`` fail
        exporter = Prometheus(host="127.0.0.1", port=0)
        with pytest.raises(ImportError, match=r"pip install 'deisa-dask\[metrics\]'"):
            exporter.start()
        assert exporter.started is False

    def test_stop_closes_the_port(self):
        pytest.importorskip("prometheus_client")
        exporter = Prometheus(host="127.0.0.1", port=0)
        exporter.start()
        port = exporter.port
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).status == 200
        exporter.stop()

        def _refused() -> bool:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1)
            except (urllib.error.URLError, ConnectionError, OSError):
                return True
            return False

        assert wait_for(_refused, timeout=5), "the metrics port is still accepting connections after stop()"

    def test_stop_skips_waiting_for_a_frozen_loop_at_finalization(self, monkeypatch):
        # ``Deisa.__del__`` stops the exporter during interpreter finalization, when the serve_forever thread is
        # already frozen: waiting for it (shutdown/join) would hang the exiting process forever. Closing the
        # socket is all that is needed then.
        exporter = Prometheus(host="127.0.0.1", port=0)
        calls: List[str] = []

        class _Server:
            def shutdown(self) -> None:
                raise AssertionError("shutdown() waits for the frozen serve_forever loop")

            def server_close(self) -> None:
                calls.append("close")

        class _FrozenThread:
            def is_alive(self) -> bool:
                return True

            def join(self, timeout=None) -> None:
                raise AssertionError("join() waits for the frozen serve_forever loop")

        exporter._started = True
        exporter._server = _Server()
        exporter._thread = _FrozenThread()
        monkeypatch.setattr(sys, "is_finalizing", lambda: True)
        exporter.stop()
        assert calls == ["close"]

    def test_stop_asks_a_live_loop_to_stop(self, monkeypatch):
        # Outside finalization the serve_forever loop can acknowledge: stop() must still ask it to (and join it).
        exporter = Prometheus(host="127.0.0.1", port=0)
        calls: List[str] = []

        class _Server:
            def shutdown(self) -> None:
                calls.append("shutdown")

            def server_close(self) -> None:
                calls.append("close")

        class _LiveThread:
            def is_alive(self) -> bool:
                return True

            def join(self, timeout=None) -> None:
                calls.append("join")

        exporter._started = True
        exporter._server = _Server()
        exporter._thread = _LiveThread()
        monkeypatch.setattr(sys, "is_finalizing", lambda: False)
        exporter.stop()
        assert calls == ["shutdown", "close", "join"]


# --------------------------------------------------------------------------- built-in metrics


def _chunk_entries(count: int, shape=(4, 4), dtype="float64"):
    return [{"chunk_position": (i, 0), "shape": shape, "dtype": dtype} for i in range(count)]


class TestBuiltinMetrics:
    def test_payload_stats_counts_chunks_once_per_bridge(self):
        # The precompute path ships several entries per chunk (one per reduction): still one chunk, and the
        # byte count is what actually crossed the wire.
        entries = [
            {"chunk_position": (0, 0), "shape": (2,), "dtype": "float64"},
            {"chunk_position": (0, 0), "shape": (4, 4), "dtype": "float64"},
            {"chunk_position": (1, 0), "shape": (4, 4), "dtype": "float64"},
        ]
        chunks, nbytes = _payload_stats(entries)
        assert chunks == 2
        assert nbytes == (2 + 16 + 16) * 8

    def test_simulated_cycle_records_builtin_and_user_metrics(self, tmp_path):
        path = tmp_path / "deisa-metrics.inp"

        def cb_user_metric(window):
            arr = window[0]
            assert arr.timestep == 3
            d.export("user_metric", arr.sum().compute(), timestep=arr.timestep)

        d = _make_deisa(Influx(str(path), flush_every=1))
        callback_id = _register(d, cb_user_metric)
        d._on_timestep_received("a", 3, _chunk_entries(2))
        _run_one_callback(d, callback_id, "a", 3)
        d._stop_exporter()
        store = d._store

        timestep = store.get(METRIC_TIMESTEP, 3)
        assert timestep is not None
        assert timestep.value == 3.0
        assert timestep.tags == {"array": "a"}

        chunks = store.get(METRIC_CHUNKS_RECEIVED, 3)
        assert chunks is not None and chunks.value == 2.0 and chunks.tags == {"array": "a"}
        received_bytes = store.get(METRIC_BYTES_RECEIVED, 3)
        assert received_bytes is not None and received_bytes.value == float(2 * 4 * 4 * 8)

        duration = store.get(METRIC_CALLBACK_DURATION, 3)
        assert duration is not None
        assert duration.value >= 0.0
        assert duration.tags == {"callback": "cb_user_metric", "array": "a"}

        lag = store.get(METRIC_TIMESTEP_LAG, 3)
        assert lag is not None
        assert lag.value >= 0.0
        assert lag.tags == {"callback": "cb_user_metric", "array": "a"}

        user = store.get("user_metric", 3)
        assert user is not None
        assert user.value == 0.0  # the zeros array we delivered
        assert user.tags == {"callback": "cb_user_metric", "array": "a"}

        written = {line["measurement"] for line in parse_ilp_lines(path.read_text())}
        assert {
            METRIC_TIMESTEP,
            METRIC_CHUNKS_RECEIVED,
            METRIC_BYTES_RECEIVED,
            METRIC_CALLBACK_DURATION,
            METRIC_TIMESTEP_LAG,
            "user_metric",
        } <= written

    def test_cumulative_counters_accumulate_across_timesteps(self, tmp_path):
        d = _make_deisa(Influx(str(tmp_path / "deisa.inp"), flush_every=1))
        d._on_timestep_received("a", 1, _chunk_entries(2))
        d._on_timestep_received("a", 2, _chunk_entries(3))
        d._stop_exporter()
        assert d._store.get(METRIC_CHUNKS_RECEIVED, 1).value == 2.0
        assert d._store.get(METRIC_CHUNKS_RECEIVED, 2).value == 5.0
        assert d._store.get(METRIC_TIMESTEP, 2).value == 2.0

    def test_lag_is_recorded_when_events_pipeline(self, tmp_path):
        # Finding 3: the next event of an array arrives while the previous callback still runs (the normal case),
        # so arrivals are keyed by (array, timestep). Keyed by array alone, neither lag sample was recorded.
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=1))
        callback_id = _register(d, lambda window: None)
        d._on_timestep_received("a", 1, _chunk_entries(1))
        d._on_timestep_received("a", 2, _chunk_entries(1))  # pipelined: arrives before callback 1 runs
        _run_one_callback(d, callback_id, "a", 1)
        _run_one_callback(d, callback_id, "a", 2)
        d._stop_exporter()
        lag_lines = [line for line in parse_ilp_lines(path.read_text()) if line["measurement"] == METRIC_TIMESTEP_LAG]
        assert sorted(int(line["tags"]["timestep"]) for line in lag_lines) == [1, 2]
        assert all(line["tags"]["array"] == "a" for line in lag_lines)
        assert all(line["value"] >= 0.0 for line in lag_lines)
        assert d._timestep_arrival == {}  # consumed one by one, so nothing is left over

    def test_pending_arrivals_are_bounded(self, tmp_path):
        # A timestep whose window never fills must not grow the arrival map forever.
        d = _make_deisa(Influx(str(tmp_path / "deisa.inp"), flush_every=1))
        for timestep in range(MAX_TRACKED_TIMESTEP_ARRIVALS + 50):
            d._on_timestep_received("a", timestep, _chunk_entries(1))
        d._stop_exporter()
        assert len(d._timestep_arrival) == MAX_TRACKED_TIMESTEP_ARRIVALS
        # The newest arrivals survive, the oldest are evicted.
        assert ("a", MAX_TRACKED_TIMESTEP_ARRIVALS + 49) in d._timestep_arrival
        assert ("a", 0) not in d._timestep_arrival

    def test_callback_exception_is_counted(self, tmp_path):
        def cb_raising(window):
            raise ValueError("boom")

        d = _make_deisa(Influx(str(tmp_path / "deisa.inp"), flush_every=1))
        callback_id = _register(d, cb_raising)
        d._on_timestep_received("a", 1, _chunk_entries(1))
        _run_one_callback(d, callback_id, "a", 1)
        d._stop_exporter()
        sample = d._store.get(METRIC_CALLBACK_EXCEPTIONS, 1)
        assert sample is not None
        assert sample.value == 1.0
        assert sample.tags == {"callback": "cb_raising", "array": "a"}

    def test_callback_exceptions_zero_baseline_on_a_clean_run(self, tmp_path):
        # A clean run must still expose the counter: the dashboard panel queries
        # ``deisa_callback_exceptions_total{callback=~"$callback"}`` and a series that never existed renders as
        # "No data". One zero-valued sample per timestep, with the labels of the failure path.
        path = tmp_path / "deisa-metrics.inp"
        d = _make_deisa(Influx(str(path), flush_every=1))
        callback_id = _register(d, lambda window: None)
        for timestep in (1, 2, 3):
            d._on_timestep_received("a", timestep, _chunk_entries(1))
            _run_one_callback(d, callback_id, "a", timestep)
        d._stop_exporter()
        store = d._store
        assert store is not None
        for timestep in (1, 2, 3):
            sample = store.get(METRIC_CALLBACK_EXCEPTIONS, timestep)
            assert sample is not None
            assert sample.value == 0.0
            assert sample.tags == {"callback": "<lambda>", "array": "a"}
        lines = [
            line for line in parse_ilp_lines(path.read_text()) if line["measurement"] == METRIC_CALLBACK_EXCEPTIONS
        ]
        assert sorted(int(line["tags"]["timestep"]) for line in lines) == [1, 2, 3]
        assert all(line["value"] == 0.0 for line in lines)
        assert all(line["tags"]["callback"] == "<lambda>" for line in lines)

    def test_callback_exceptions_baseline_follows_the_counter(self, tmp_path):
        # The baseline is the cumulative counter, not a constant zero: after a failure, the failing timestep
        # reports 1 (the failure path writes last for that timestep) and later clean timesteps keep reporting 1.
        def cb_flaky(window):
            if window[0].timestep == 1:
                raise ValueError("boom")

        d = _make_deisa(Influx(str(tmp_path / "deisa-metrics.inp"), flush_every=1))
        callback_id = _register(d, cb_flaky)
        for timestep in (1, 2):
            d._on_timestep_received("a", timestep, _chunk_entries(1))
            _run_one_callback(d, callback_id, "a", timestep)
        d._stop_exporter()
        store = d._store
        assert store is not None
        failed = store.get(METRIC_CALLBACK_EXCEPTIONS, 1)
        later = store.get(METRIC_CALLBACK_EXCEPTIONS, 2)
        assert failed is not None and failed.value == 1.0
        assert later is not None and later.value == 1.0

    def test_no_builtin_metrics_when_export_is_disabled(self):
        d = _make_deisa(None)
        d._on_timestep_received("a", 1, _chunk_entries(2))
        assert d._store is None
        assert d._timestep_arrival == {}
        assert d._chunks_received == {}


# --------------------------------------------------------------------------- validation helpers


class TestValidationHelpers:
    def test_validate_key_accepts_identifier_subset(self):
        for key in ("a", "_a", "A9", "deisa_timestep", "_"):
            assert validate_key(key) == key

    def test_validate_key_message_has_a_corrective_example(self):
        with pytest.raises(ValueError) as excinfo:
            validate_key("temperature sum")
        assert "temperature_sum" in str(excinfo.value)

    def test_coerce_value_rejects_ndarray(self):
        with pytest.raises(TypeError):
            coerce_value(np.zeros(3))

    def test_coerce_timestep_accepts_numpy_int(self):
        assert coerce_timestep(np.int32(3)) == 3
