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
import abc
import asyncio
import gc
import inspect
import json
import logging
import os.path
import threading
import time
import urllib.request
from collections import deque
from typing import Any, Dict, List

import dask
import dask.array as da
import numpy as np
import pytest
from deisa.core.types import DeisaArray, Window
from distributed import Client, LocalCluster, Queue, Variable
from TestSimulator import TestSimulation
from utils import (
    FakeCartComm,
    FakeComm,
    _make_callback,
    async_close_bridges,
    async_map,
    dask_array_element_wise_equal,
    run_on_all_ranks,
    wait_for,
)

from deisa.dask import Bridge, Deisa
from deisa.dask.deisa import DEFAULT_SLIDING_WINDOW_SIZE
from deisa.dask.export import Influx, Prometheus
from deisa.dask.precompute_analyzer import RawFieldReadError, UnsupportedReductionError
from deisa.dask.utils import build_deisa_array

logging.basicConfig(level=logging.DEBUG)

META_A = {"a": {"global_shape": (8, 8), "chunk_shape": (4, 4)}}


def _tile_piece(payload: np.ndarray, position: tuple[int, ...]) -> dict:
    """One topic-event ``futures`` entry: the piece's metadata travels with its future."""
    return {
        "future": dask.delayed(payload),
        "shape": payload.shape,
        "dtype": payload.dtype,
        "chunk_position": tuple(int(i) for i in position),
    }


class _FakeClient:
    """Minimal client surface used by Deisa._register_callback_impl."""

    def __init__(self):
        self.subscribed = []

    def subscribe_topic(self, name, handler):  # noqa: D102
        self.subscribed.append(name)

    def close(self):  # noqa: D102
        pass


class _FakeHandshake:
    """Minimal handshake surface used by Deisa._register_callback_impl."""

    def __init__(self):
        self.branches: Dict[str, Any] = {}

    def set_task_branches(self, array_name, hints):  # noqa: D102
        self.branches[array_name] = hints


def _make_deisa_stub() -> Deisa:
    """A Deisa instance with the registration surfaces stubbed (no cluster)."""
    d = Deisa.__new__(Deisa)
    d.client = _FakeClient()
    d.handshake = _FakeHandshake()
    d.arrays_metadata = META_A
    d._callbacks = {}
    d._callbacks_by_array = {}
    d._topic_handlers = {}
    d._callback_reductions = {}
    d._callback_seq = 0
    d._branch_groups = {}
    d._tasks = set()
    d._execute_callbacks_called = False
    return d


@pytest.mark.timeout(10)
@pytest.mark.xdist_group(name="serial")
class TestDeisaCtor:
    @pytest.fixture(scope="class")
    def env_setup_tcp_cluster(self):
        cluster = LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=True,
            dashboard_address=":0",
            worker_dashboard_address=":0",
            host="127.0.0.1",
            scheduler_port=0,
        )
        client = Client(cluster)
        client.wait_for_workers(1, timeout=20)
        yield cluster
        cluster.close()

    def test_deisa_ctor_str(self, env_setup_tcp_cluster):
        cluster = env_setup_tcp_cluster
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = cluster.scheduler_address
        deisa = Deisa(wait_for_go=False)
        assert deisa.client is not None, "Deisa should not be None"
        assert deisa.client.scheduler.address == cluster.scheduler_address, "Client should be the same as scheduler"

    def test_deisa_ctor_scheduler_file(self, env_setup_tcp_cluster, tmp_path):
        cluster = env_setup_tcp_cluster
        # ``Client(scheduler_file=...)`` only reads "address", so write it at runtime from the live cluster.
        scheduler_file = tmp_path / "scheduler.json"
        scheduler_file.write_text(json.dumps({"address": cluster.scheduler_address}))
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = str(scheduler_file)
        deisa = Deisa(wait_for_go=False)
        assert deisa.client is not None, "Deisa should not be None"
        assert deisa.client.scheduler.address == cluster.scheduler_address, "Client should be the same as scheduler"

    @pytest.mark.flaky(retries=3, delay=1)
    def test_deisa_ctor_scheduler_file_error(self):
        with pytest.raises(ValueError) as _:
            f = os.path.abspath(os.path.dirname(__file__)) + os.path.sep + "test-scheduler-error.json"
            os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = f
            Deisa(wait_for_go=False)


# ---------------------------------------------------------------------------
# Deisa registration surface tests (cluster-free stubs)
# ---------------------------------------------------------------------------
class TestDeisaRegistration:
    def test_registration_success_stores_callback_payload(self):
        """A successful registration stores the payload in ``_callbacks``.

        The topic handler can only fire a callback whose payload lives in ``_callbacks``; it must be stored once every
        step that can raise has succeeded.
        """
        d = _make_deisa_stub()
        cb = _make_callback("reg_ok", "s = arr.sum()\nreturn s.compute()")
        cid = d._register_callback_impl(cb, [Window("a", size=1)], exception_handler=None, when="AND", precompute=True)
        assert cid in d._callbacks
        assert d._callbacks[cid]["callback"] is cb
        assert d._callbacks[cid]["array_names"] == ["a"]
        assert cid in d._callbacks_by_array["a"]
        # Topic subscription happened for the registered array.
        assert "a" in d.client.subscribed
        # Branches are merged in memory at registration; the handshake actor is
        # filed only by execute_callbacks (the per-cycle filing boundary).
        assert d._branch_groups["a"]
        d._flush_branches_to_handshake()
        assert d.handshake.branches["a"]

    def test_branches_attributed_to_registered_array_not_first_declared(self):
        """A callback registered on the SECOND declared array gets branches for THAT array.

        Regression: ``_register_callback_impl`` analysed against the client's whole ``arrays_metadata``, so a
        ``pressure``-only callback's reductions were attributed to ``temperature`` (whichever array came first in
        the metadata dict) and ``pressure`` -- the array it was actually registered on -- got no branches at all.
        """
        d = _make_deisa_stub()
        d.arrays_metadata = {
            "temperature": {"global_shape": (8, 8), "chunk_shape": (4, 4)},
            "pressure": {"global_shape": (8, 8), "chunk_shape": (4, 4)},
        }
        cb = _make_callback("pressure_only", "s = arr.sum()\nreturn s.compute()")
        cid = d._register_callback_impl(
            cb, [Window("pressure", size=1)], exception_handler=None, when="AND", precompute=True
        )
        # The branch must be filed under the registered array, never under the first-declared one.
        assert set(d._branch_groups) == {"pressure"}, d._branch_groups
        assert all(b.input_name == "pressure" for b in d._branch_groups["pressure"])
        assert set(d._callback_reductions[cid]) == {"pressure"}

    def test_registration_failure_leaves_no_trace(self):
        """A registration whose analysis raises leaks nothing.

        ``_callbacks[callback_id]`` is written only AFTER the analysis; a raising analysis must leave no half-registered
        entry that ``unregister_callback`` could never reach.
        """
        d = _make_deisa_stub()
        cb = _make_callback("reg_fail", "s = (arr - arr.mean()).sum()\nreturn s.compute()")
        with pytest.raises(UnsupportedReductionError):
            d._register_callback_impl(cb, [Window("a", size=1)], exception_handler=None, when="AND", precompute=True)
        assert d._callbacks == {}
        assert d._callbacks_by_array == {}
        assert d.client.subscribed == []

    def test_raw_refusal_does_not_merge_branch_groups(self):
        """A raw-read refusal must leave no partial branch state behind at registration."""
        d = _make_deisa_stub()
        cb = _make_callback("reg_raw_fail", "plot(arr)\ns = arr.sum()\nreturn s.compute()")
        with pytest.raises(RawFieldReadError):
            d._register_callback_impl(cb, [Window("a", size=1)], exception_handler=None, when="AND", precompute=True)
        # Same no-trace contract as the UnsupportedReductionError case.
        assert d._callbacks == {}
        assert d._callbacks_by_array == {}
        assert d._branch_groups == {}
        assert d.client.subscribed == []

    def test_precompute_false_allows_raw_reads_with_warning(self, caplog):
        """``precompute=False`` skips the analysis entirely: raw reads are allowed with a warning."""
        d = _make_deisa_stub()
        cb = _make_callback("reg_raw_ok", "plot(arr)\ns = arr.sum()\nreturn s.compute()")
        with caplog.at_level(logging.WARNING):
            cid = d._register_callback_impl(
                cb, [Window("a", size=1)], exception_handler=None, when="AND", precompute=False
            )
        assert cid in d._callbacks
        assert "full-chunk scatter path" in caplog.text


class TestTileDaskBlocksUnevenChunks:
    """Pieces of DIFFERENT shapes must tile correctly, driven by their chunk positions.

    This is the analytics half of uneven MPI chunk distribution. Before the position-driven rewrite, two ranks with
    chunks (1,)/(2,) on a global (3,) array raised ``Mismatch between number of blocks (2) and expected number from
    global_shape (3,) with block shape (1,)``.
    """

    @pytest.fixture(autouse=True)
    def _local_scheduler(self):
        """Tile with a local scheduler: a Client left behind by another test in this xdist worker must not schedule."""
        with dask.config.set(scheduler="sync"):
            yield

    @staticmethod
    def _uneven_pieces(array: np.ndarray, axis_lengths: List[List[int]]):
        """Cut ``array`` into one piece per chunk position, splitting each axis by ``axis_lengths[axis]``."""
        offsets = [np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(int) for lengths in axis_lengths]
        pieces = []
        for position in np.ndindex(*(len(lengths) for lengths in axis_lengths)):
            slices = tuple(
                slice(int(offsets[axis][p]), int(offsets[axis][p] + axis_lengths[axis][p]))
                for axis, p in enumerate(position)
            )
            pieces.append(_tile_piece(array[slices], tuple(int(p) for p in position)))
        return pieces

    def test_field_case_one_dimensional_uneven_chunks(self):
        """The reported failure: two ranks, chunks (1,) at position (0,) and (2,) at position (1,)."""
        data = np.array([1.0, 2.0, 3.0])
        pieces = [_tile_piece(data[0:1], (0,)), _tile_piece(data[1:3], (1,))]

        darr = Deisa._Deisa__tile_dask_blocks(pieces, (3,))

        assert darr.shape == (3,)
        assert darr.chunks == ((1, 2),)
        assert np.array_equal(darr.compute(), data)
        assert darr.sum().compute() == pytest.approx(6.0)

    @pytest.mark.parametrize(
        "axis_lengths",
        [
            [[1, 3], [2, 2]],
            [[3, 1], [2, 2]],
            [[2, 2], [1, 3]],
            [[1, 3], [3, 1]],
        ],
    )
    def test_two_dimensional_uneven_chunks(self, axis_lengths):
        data = np.arange(16.0).reshape(4, 4)
        pieces = self._uneven_pieces(data, axis_lengths)

        darr = Deisa._Deisa__tile_dask_blocks(pieces, (4, 4))

        assert darr.shape == (4, 4)
        assert darr.chunks == tuple(tuple(lengths) for lengths in axis_lengths)
        assert np.array_equal(darr.compute(), data)
        assert darr.sum().compute() == pytest.approx(data.sum())

    def test_three_dimensional_uneven_chunks(self):
        data = np.arange(2 * 3 * 5).reshape(2, 3, 5).astype(np.float64)
        pieces = self._uneven_pieces(data, [[1, 1], [2, 1], [1, 4]])

        darr = Deisa._Deisa__tile_dask_blocks(pieces, data.shape)

        assert np.array_equal(darr.compute(), data)
        assert darr.sum().compute() == pytest.approx(data.sum())

    def test_pieces_are_placed_by_position_not_by_order(self):
        data = np.arange(16.0).reshape(4, 4)
        pieces = self._uneven_pieces(data, [[1, 3], [2, 2]])

        darr = Deisa._Deisa__tile_dask_blocks(list(reversed(pieces)), (4, 4))

        assert np.array_equal(darr.compute(), data)

    def test_gap_in_coverage_is_loud(self):
        data = np.arange(3.0)
        pieces = [_tile_piece(data[0:1], (0,)), _tile_piece(data[2:3], (2,))]

        with pytest.raises(ValueError, match="Missing chunk at position 1 on axis 0"):
            Deisa._Deisa__tile_dask_blocks(pieces, (3,))

    def test_position_collision_with_conflicting_shapes_is_loud(self):
        data = np.arange(3.0)
        pieces = [_tile_piece(data[0:1], (0,)), _tile_piece(data[1:3], (0,))]

        with pytest.raises(ValueError, match=r"Conflicting block shapes at chunk position \(0,\) on axis 0"):
            Deisa._Deisa__tile_dask_blocks(pieces, (3,))

    def test_coverage_shortfall_names_axis_and_extent(self):
        data = np.arange(3.0)
        pieces = [_tile_piece(data[0:1], (0,)), _tile_piece(data[1:2], (1,))]

        with pytest.raises(ValueError, match="cover 2 element"):
            Deisa._Deisa__tile_dask_blocks(pieces, (3,))

    def test_misaligned_position_arity_is_loud(self):
        """A chunk position with the wrong number of coordinates cannot be placed on the grid."""
        data = np.arange(3.0)
        pieces = [_tile_piece(data[0:1], (0, 0)), _tile_piece(data[1:3], (1, 0))]

        with pytest.raises(ValueError, match="coordinate\\(s\\) for a 1-dimensional array"):
            Deisa._Deisa__tile_dask_blocks(pieces, (3,))

    def test_uniform_grid_tiles_when_every_piece_declares_its_own_position(self):
        """A uniform grid stays expressible: each piece declares its TRUE position -- only guessing is banned."""
        data = np.arange(16.0).reshape(4, 4)
        pieces = [_tile_piece(data[x : x + 2, y : y + 2], (x // 2, y // 2)) for x in (0, 2) for y in (0, 2)]

        darr = Deisa._Deisa__tile_dask_blocks(pieces, (4, 4))

        assert darr.chunks == ((2, 2), (2, 2))
        assert np.array_equal(darr.compute(), data)

    def test_duplicate_chunk_positions_are_loud(self):
        """Metadata declaring ONE chunk position for every rank describes no layout: refuse instead of guessing."""
        data = np.arange(16.0).reshape(4, 4)
        pieces = [_tile_piece(data[x : x + 2, y : y + 2], (0, 0)) for x in (0, 2) for y in (0, 2)]

        with pytest.raises(
            ValueError,
            match=r"4 pieces claim the same chunk position \(0, 0\) for a 2-axis array \(axes 0\.\.1\): chunk "
            r"positions are explicit and must be distinct; the gather metadata is inconsistent\.",
        ):
            Deisa._Deisa__tile_dask_blocks(pieces, (4, 4))

    def test_duplicate_chunk_positions_in_one_dimension_are_loud(self):
        data = np.arange(6.0)
        pieces = [_tile_piece(data[0:2], (0,)), _tile_piece(data[2:4], (0,))]

        with pytest.raises(
            ValueError,
            match=r"2 pieces claim the same chunk position \(0,\) for a 1-axis array \(axes 0\.\.0\)",
        ):
            Deisa._Deisa__tile_dask_blocks(pieces, (6,))

    def test_grid_extent_from_positions_reads_observed_positions(self):
        from deisa.dask.deisa import _grid_extent_from_positions

        assert _grid_extent_from_positions([(0,), (1,)]) == (2,)
        assert _grid_extent_from_positions([(0, 0), (0, 1), (1, 0)]) == (2, 2)
        assert _grid_extent_from_positions([]) is None
        # One entry per (bridge, reduction) repeats a bridge's position: the extent still comes from the positions.
        assert _grid_extent_from_positions([(0, 1), (0, 1), (1, 0)]) == (2, 2)
        assert _grid_extent_from_positions([(0, 0)]) == (1, 1)

    def test_grid_extent_from_positions_rejects_mixed_arity(self):
        """Positions with a different number of coordinates cannot describe one grid."""
        from deisa.dask.deisa import _grid_extent_from_positions

        with pytest.raises(ValueError, match="do not all have the same number of coordinates"):
            _grid_extent_from_positions([(0,), (0, 0)])


class TestUsingDaskCluster:
    @pytest.fixture(scope="function", params=[1, 2])
    def env_setup(self, request):
        print(f"setup env_setup with {request.param} workers", flush=True)
        self.state: Dict[str, Any] = {"counter": 0}
        cluster = LocalCluster(
            n_workers=request.param,
            threads_per_worker=1,
            processes=True,
            dashboard_address=":0",
            worker_dashboard_address=":0",
        )
        cluster.wait_for_workers(request.param, timeout=10)
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = cluster.scheduler_address
        client = Client(cluster, name="env_setup")
        yield client, cluster
        # teardown
        client.close()
        cluster.close()

    @pytest.mark.parametrize("global_shape", [(32, 32), (32, 16), (16, 32)])
    @pytest.mark.parametrize("local_shape", [(16, 16), (2, 2), (8, 1), (8, 1)])
    def test_reconstruct_global_dask_array_2d(self, env_setup, global_shape, local_shape):
        print(f"global_shape={global_shape} local_shape={local_shape}")

        state = da.random.RandomState(42)
        global_data = state.random(global_shape)
        values = global_data.compute()

        global_len_x, global_len_y = global_shape
        local_len_x, local_len_y = local_shape

        expected_nb_blocks = global_len_x // local_len_x * global_len_y // local_len_y

        # create one piece per mpi rank, each carrying its own chunk position
        pieces = []
        for x in range(0, global_len_x, local_len_x):
            for y in range(0, global_len_y, local_len_y):
                piece = values[x : x + local_len_x, y : y + local_len_y]
                pieces.append(_tile_piece(piece, (x // local_len_x, y // local_len_y)))

        assert len(pieces) == expected_nb_blocks, "number of blocks does not match expected"

        # tested method
        reconstructed_global_data = Deisa._Deisa__tile_dask_blocks(pieces, global_shape)  # access private staticmethod

        assert reconstructed_global_data.shape == global_data.shape, (
            "reconstructed global data shape does not match original"
        )
        assert reconstructed_global_data.chunksize == (local_len_x, local_len_y), (
            "reconstructed global data chunksize does not match original"
        )
        assert dask_array_element_wise_equal(reconstructed_global_data, global_data), (
            "reconstructed global data does not match original"
        )

    @pytest.mark.parametrize("global_shape", [(32, 32, 32), (32, 32, 16), (32, 16, 32), (16, 32, 32), (64, 32, 16)])
    @pytest.mark.parametrize("local_shape", [(16, 16, 16), (8, 8, 1), (8, 1, 8), (1, 8, 8)])
    def test_reconstruct_global_dask_array_3d(self, env_setup, global_shape, local_shape):
        print(f"global_shape={global_shape} local_shape={local_shape}")

        state = da.random.RandomState(42)
        global_data = state.random(global_shape)
        values = global_data.compute()

        global_len_x, global_len_y, global_len_z = global_shape
        local_len_x, local_len_y, local_len_z = local_shape

        expected_nb_blocks = global_len_x // local_len_x * global_len_y // local_len_y * global_len_z // local_len_z

        # create one piece per mpi rank, each carrying its own chunk position
        pieces = []
        for x in range(0, global_len_x, local_len_x):
            for y in range(0, global_len_y, local_len_y):
                for z in range(0, global_len_z, local_len_z):
                    piece = values[x : x + local_len_x, y : y + local_len_y, z : z + local_len_z]
                    pieces.append(_tile_piece(piece, (x // local_len_x, y // local_len_y, z // local_len_z)))

        assert len(pieces) == expected_nb_blocks, "number of blocks does not match expected"

        # tested method
        reconstructed_global_data = Deisa._Deisa__tile_dask_blocks(pieces, global_shape)  # access private staticmethod

        assert reconstructed_global_data.shape == global_data.shape, (
            "reconstructed global data shape does not match original"
        )
        assert reconstructed_global_data.chunksize == (local_len_x, local_len_y, local_len_z), (
            "reconstructed global data chunksize does not match original"
        )
        assert dask_array_element_wise_equal(reconstructed_global_data, global_data), (
            "reconstructed global data does not match original"
        )

    def test_reconstruct_global_dask_array_none(self, env_setup):
        with pytest.raises(ValueError):
            Deisa._Deisa__tile_dask_blocks(None, (2, 2))  # access private staticmethod

    def test_reconstruct_global_dask_array_empty(self, env_setup):
        with pytest.raises(ValueError):
            Deisa._Deisa__tile_dask_blocks([], (2, 2))  # access private staticmethod

    def test_dask_queue(self, env_setup):
        client, cluster = env_setup

        q = Queue("Test", client=client)

        np.random.seed(42)

        datas = []
        for _ in range(1):
            data = np.random.random((2, 2))
            datas.append(data)

            f = client.scatter(data, direct=True)
            to_send = {"shape": data.shape, "dtype": data.dtype, "f": f, "f_key": f.key}
            q.put(to_send)

        # get 1
        res = q.get()

        assert res["shape"] == datas[0].shape
        assert res["dtype"] == datas[0].dtype

        darr = da.from_delayed(dask.delayed(res["f"]), res["shape"], dtype=res["dtype"])
        assert darr.compute().all() == datas[0].all()
        assert darr.sum().compute() == datas[0].sum()

    def test_dask_variable(self, env_setup):
        client, cluster = env_setup

        v = Variable("Test", client=client)

        np.random.seed(42)
        data = np.random.random((2, 2))

        f = client.scatter(data, direct=True)
        v.set({"shape": data.shape, "dtype": data.dtype, "f": f, "f_key": f.key})

        res = v.get()
        assert res["shape"] == data.shape
        assert res["dtype"] == data.dtype

        darr = da.from_delayed(dask.delayed(res["f"]), res["shape"], dtype=res["dtype"])
        darr = build_deisa_array(darr, 0)
        assert isinstance(darr, DeisaArray)
        assert darr.compute().shape == (2, 2)
        assert darr.compute().all() == data.all()
        assert darr.sum().compute() == data.sum()
        assert darr.t == 0

    class RegisterAndCheck(abc.ABC):
        @abc.abstractmethod
        def register_cb(self, state, deisa, expected_window_size): ...

        @abc.abstractmethod
        def check(self, state, i, expected: Dict): ...

        @staticmethod
        def check_array(array_name, state, i, expected):
            assert array_name in state
            assert state[array_name][-1].t == i, "callback was not called with correct timestep"
            assert dask_array_element_wise_equal(state[array_name][-1], expected[array_name]["global_da"]), (
                "callback was not called with correct data"
            )
            assert (
                len(state[array_name]) == min(i, expected[array_name]["window_size"])
                if expected[array_name]["window_size"] is not None
                else DEFAULT_SLIDING_WINDOW_SIZE
            ), (
                f"callback was not called with correct window size. "
                f"{len(state[array_name])=} != {min(i, expected[array_name]['window_size'])=}"
            )

            # Run some compute using the data. This checks that we can use the data.
            for darr in state[array_name]:
                s = darr.sum().compute()
                print(f"arr={array_name}, t={darr.t}, sum={s}", flush=True)

        @staticmethod
        def exception_handler(e: BaseException):
            print(e)
            pytest.fail()

    class SingleArrayName(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            def cb(temperature: List[DeisaArray]):
                state["temperature"] = temperature
                state["counter"] += 1

            deisa.register_callback(
                cb,
                Window("temperature", size=expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                exception_handler=self.exception_handler,
                precompute=False,
            )

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)

    class TwoArrayName(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            def cb(temperature: List[DeisaArray], pressure: List[DeisaArray]):
                state["temperature"] = temperature
                state["pressure"] = pressure
                state["counter"] += 1

            deisa.register_callback(
                cb,
                Window("temperature", size=expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                Window("pressure", size=expected_window_size["pressure"])
                if expected_window_size["pressure"]
                else "pressure",
                exception_handler=self.exception_handler,
                precompute=False,
            )

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)
            self.check_array("pressure", state, i, expected)

    class SingleArrayNameDecorator(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            @deisa.register(
                Window("temperature", size=expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                exception_handler=self.exception_handler,
                precompute=False,
            )
            def cb(temperature: List[DeisaArray]):
                state["temperature"] = temperature
                state["counter"] += 1

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)

    class TwoArrayNameDecorator(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            @deisa.register(
                Window("temperature", expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                Window("pressure", expected_window_size["pressure"])
                if expected_window_size["pressure"]
                else "pressure",
                exception_handler=self.exception_handler,
                precompute=False,
            )
            def cb(temperature: List[DeisaArray], pressure: List[DeisaArray]):
                state["temperature"] = temperature
                state["pressure"] = pressure
                state["counter"] += 1

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)
            self.check_array("pressure", state, i, expected)

    class ThreeArrayNameDecoratorSlow(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            @deisa.register(
                Window("temperature", expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                Window("pressure", expected_window_size["pressure"])
                if expected_window_size["pressure"]
                else "pressure",
                "density",
                exception_handler=self.exception_handler,
                precompute=False,
            )
            def cb(temperature: List[DeisaArray], pressure: List[DeisaArray], density: List[DeisaArray]):
                state["temperature"] = temperature
                state["pressure"] = pressure
                state["density"] = density
                state["counter"] += 1
                time.sleep(1)

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)
            self.check_array("pressure", state, i, expected)
            self.check_array("density", state, i, expected)

    class MapBlocks(RegisterAndCheck):
        def register_cb(self, state, deisa, expected_window_size: dict[str, int | None]):
            def map_block_function(block, block_info=None):
                return np.array([[1]])

            @deisa.register(
                Window("temperature", size=expected_window_size["temperature"])
                if expected_window_size["temperature"]
                else "temperature",
                exception_handler=self.exception_handler,
                # map_blocks(...).compute() materializes the array on the
                # bridge (no chunk-local reduction to precompute), so this
                # callback uses the legacy full-chunk path.
                precompute=False,
            )
            def cb(temperature: List[DeisaArray]):
                meta = np.array([[0]])
                res = temperature[-1].map_blocks(map_block_function, dtype=int, meta=meta).compute()

                if "map_block" not in state:
                    state["map_block"] = 0

                state["map_block"] += res.sum()
                state["temperature"] = temperature
                state["counter"] += 1

        def check(self, state, i, expected):
            self.check_array("temperature", state, i, expected)
            assert state["map_block"] == i * state["temperature"][-1].npartitions, "map_block function was not called"

    @pytest.mark.filterwarnings("error")
    # The ceiling spans fixture setup too (pytest-timeout's func_only default), and each item spawns a fresh
    # LocalCluster; 90 s keeps a wedged item bounded without failing on that spawn cost.
    @pytest.mark.timeout(90)
    @pytest.mark.parametrize("temperature_global_grid_size", [(8, 8)])
    @pytest.mark.parametrize("temperature_window_size", [None, 1, 3])
    @pytest.mark.parametrize("pressure_global_grid_size", [(8, 8)])
    @pytest.mark.parametrize("pressure_window_size", [None, 1])
    @pytest.mark.parametrize("mpi_parallelism", [(2, 2)])
    @pytest.mark.parametrize("nb_iterations", [1, 10])
    @pytest.mark.parametrize(
        "register_fn",
        [
            SingleArrayName(),
            TwoArrayName(),
            SingleArrayNameDecorator(),
            TwoArrayNameDecorator(),
            ThreeArrayNameDecoratorSlow(),
            MapBlocks(),
        ],
    )
    def test_register_callback(
        self,
        temperature_global_grid_size: tuple,
        pressure_global_grid_size: tuple,
        mpi_parallelism: tuple,
        nb_iterations: int,
        temperature_window_size: int,
        pressure_window_size: int,
        register_fn: RegisterAndCheck,
        env_setup,
    ):
        print(
            f"temperature_global_grid_size={temperature_global_grid_size}, "
            f"pressure_global_grid_size={pressure_global_grid_size}, "
            f"mpi_parallelism={mpi_parallelism}, "
            f"nb_iterations={nb_iterations}, "
            f"temperature_window_size={temperature_window_size}, "
            f"pressure_window_size={pressure_window_size}, "
            f"register_fn={register_fn}"
        )

        client, cluster = env_setup

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "temperature": {
                    "global_shape": temperature_global_grid_size,
                    "chunk_shape": tuple(g // p for g, p in zip(temperature_global_grid_size, mpi_parallelism)),
                },
                "pressure": {
                    "global_shape": pressure_global_grid_size,
                    "chunk_shape": tuple(g // p for g, p in zip(pressure_global_grid_size, mpi_parallelism)),
                },
                "density": {
                    "global_shape": pressure_global_grid_size,
                    "chunk_shape": tuple(g // p for g, p in zip(pressure_global_grid_size, mpi_parallelism)),
                },
            },
            wait_for_go=False,
        )
        deisa = Deisa()

        register_fn.register_cb(
            self.state,
            deisa,
            {"temperature": temperature_window_size, "pressure": pressure_window_size, "density": pressure_window_size},
        )

        time.sleep(0.2)  # wait for bridges and deisa to be ready

        for i in range(1, nb_iterations + 1):
            print(f"iteration {i}", flush=True)

            global_temperature, global_pressure, global_density = sim.generate_data(
                "temperature", "pressure", "density", iteration=i
            )

            gc.collect()

            global_temperature_da = da.from_array(
                global_temperature,
                chunks=tuple(size // n_chunks for size, n_chunks in zip(global_temperature.shape, mpi_parallelism)),
            )
            global_pressure_da = da.from_array(
                global_pressure,
                chunks=tuple(size // n_chunks for size, n_chunks in zip(global_pressure.shape, mpi_parallelism)),
            )

            global_density_da = da.from_array(
                global_density,
                chunks=tuple(size // n_chunks for size, n_chunks in zip(global_pressure.shape, mpi_parallelism)),
            )

            assert wait_for(lambda: self.state["counter"] == i, timeout=10), "callback was not called"

            register_fn.check(
                self.state,
                i,
                {
                    "temperature": {"global_da": global_temperature_da, "window_size": temperature_window_size},
                    "pressure": {"global_da": global_pressure_da, "window_size": pressure_window_size},
                    "density": {"global_da": global_density_da, "window_size": pressure_window_size},
                },
            )

        del sim

        # del deisa
        deisa.execute_callbacks()

    def test_callback_throws(self, env_setup):
        client, cluster = env_setup
        global_grid_size = (8, 8)
        mpi_parallelism = (2, 2)

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "my_array": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                    "chunk_position": (0, 0),  # TODO
                }
            },
            wait_for_go=False,
        )
        deisa = Deisa()

        time.sleep(0.2)  # wait for bridges and deisa to be ready

        context = {"counter": 0, "exception_handler": 0}

        def window_callback(window: list[DeisaArray]):
            print(f"hello from window_callback. iteration={window[-1].t}", flush=True)
            context["counter"] += 1
            raise RuntimeError("Throw from user callback")

        def custom_exception_handler(exception):
            print(f"hello from custom_exception_handler. exception={exception}", flush=True)
            context["exception_handler"] += 1

        def custom_exception_handler_raise(exception):
            print(f"hello from custom_exception_handler. exception={exception}", flush=True)
            context["exception_handler"] += 1
            raise RuntimeError("Throw from user exception handler.")

        # default exception_handler
        callback_id = deisa.register_callback(window_callback, "my_array", precompute=False)
        assert callback_id is not None, "callback was not registered"
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=1)
        assert wait_for(lambda: context["counter"] == 1, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 0), "callback was not called"

        # custom error handler
        deisa.unregister_callback(callback_id)
        callback_id = deisa.register_callback(
            window_callback, "my_array", exception_handler=custom_exception_handler, precompute=False
        )
        assert callback_id is not None, "callback was not registered"
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=2)
        assert wait_for(lambda: context["counter"] == 2, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 1), "callback was not called"

        # custom error handler that throws
        deisa.unregister_callback(callback_id)
        callback_id = deisa.register_callback(
            window_callback, "my_array", exception_handler=custom_exception_handler_raise, precompute=False
        )
        assert callback_id is not None, "callback was not registered"
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=3)
        assert wait_for(lambda: context["counter"] == 3, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 2), "callback was not called"

        # callback unregistered due to unhandled exception in custom_exception_handler_raise.
        # Should no longer be called.
        sim.generate_data("my_array", iteration=4)
        assert wait_for(lambda: context["counter"] == 3, nb_checks=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 2), "callback was not called"

        async_close_bridges(sim.bridges, 4)
        deisa.execute_callbacks()

    def test_callback_throws_with_decorator(self, env_setup):
        client, cluster = env_setup
        global_grid_size = (8, 8)
        mpi_parallelism = (2, 2)

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "my_array": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                    "chunk_position": (0, 0),  # TODO
                }
            },
            wait_for_go=False,
        )
        deisa = Deisa()

        time.sleep(0.2)  # wait for bridges and deisa to be ready

        context = {"counter": 0, "exception_handler": 0}

        @deisa.register("my_array", precompute=False)
        def window_callback(my_array: list[DeisaArray]):
            print(f"hello from window_callback. iteration={my_array[-1].t}", flush=True)
            context["counter"] += 1
            raise RuntimeError("Throw from user callback")

        def custom_exception_handler(exception):
            print(f"hello from custom_exception_handler. exception={exception}", flush=True)
            context["exception_handler"] += 1

        def custom_exception_handler_raise(exception):
            print(f"hello from custom_exception_handler. exception={exception}", flush=True)
            context["exception_handler"] += 1
            raise RuntimeError("Throw from user exception handler.")

        # default exception_handler (set by decorator)
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=1)
        assert wait_for(lambda: context["counter"] == 1, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 0), "callback was not called"

        # custom error handler
        deisa.unregister_callback(window_callback)
        deisa.register_callback(
            window_callback, "my_array", exception_handler=custom_exception_handler, precompute=False
        )
        # assert window_callback.callback_id is not None, "callback was not registered"
        assert "my_array" in deisa._callbacks_by_array, "callback was not registered for my_array"
        assert len(deisa._callbacks_by_array["my_array"]) == 1, "expected exactly one callback registered"
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=2)
        assert wait_for(lambda: context["counter"] == 2, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 1), "callback was not called"

        # custom error handler that throws
        deisa.unregister_callback(window_callback)
        deisa.register_callback(
            window_callback, "my_array", exception_handler=custom_exception_handler_raise, precompute=False
        )
        # assert window_callback.callback_id is not None, "callback was not registered"
        assert "my_array" in deisa._callbacks_by_array, "callback was not registered for my_array"
        assert len(deisa._callbacks_by_array["my_array"]) == 1, "expected exactly one callback registered"
        time.sleep(0.5)
        sim.generate_data("my_array", iteration=3)
        assert wait_for(lambda: context["counter"] == 3, timeout=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 2), "callback was not called"

        # callback unregistered due to unhandled exception in custom_exception_handler_raise.
        # Should no longer be called.
        sim.generate_data("my_array", iteration=4)
        assert wait_for(lambda: context["counter"] == 3, nb_checks=10), "callback was not called"
        assert wait_for(lambda: context["exception_handler"] == 2), "callback was not called"

        async_close_bridges(sim.bridges, 4)
        deisa.execute_callbacks()

    def test_callback_bare_compute_uses_deisa_client(self, env_setup):
        """A bare ``.compute()`` inside a callback must run on the Deisa client, not the caller's default client.

        ``Deisa``'s client is created with ``set_as_default=False`` -- it must never hijack the process-wide Dask
        scheduler -- so the callback body is the one place where its client has to be scoped explicitly. Computing
        the delivered array from a foreign client releases the delivered scatter keys as soon as that graph
        finishes, evicting the chunk from the workers before the callback returns (that is what made the
        ``precompute=False`` memory control test lose the chunk in CI). ``Client.current(allow_global=False)``
        raises outside a ``Client.as_current()`` scope, so it pins the scoping without any timing dependency.
        """
        client, cluster = env_setup
        global_grid_size = (8, 8)
        mpi_parallelism = (2, 2)

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "my_array": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                    "chunk_position": (0, 0),  # TODO
                }
            },
            wait_for_go=False,
        )
        deisa = Deisa()

        time.sleep(0.2)  # wait for bridges and deisa to be ready

        context = {"client_ids": [], "sums": []}

        @deisa.register("my_array", precompute=False)
        def window_callback(my_array: list[DeisaArray]):
            context["client_ids"].append(Client.current(allow_global=False).id)
            context["sums"].append(float(my_array[-1].sum().compute()))

        global_data = sim.generate_data("my_array", iteration=1)

        assert wait_for(lambda: len(context["sums"]) == 1, timeout=10), "callback was not called"
        assert context["client_ids"] == [deisa.client.id], (
            f"callback body ran under client(s) {context['client_ids']!r}; expected the Deisa client "
            f"{deisa.client.id!r}. A foreign client must not execute the callback's bare .compute()."
        )
        assert np.isclose(context["sums"][0], float(np.sum(global_data)))

        async_close_bridges(sim.bridges, 4)
        deisa.execute_callbacks()

    @pytest.mark.parametrize("nb_bridges", [1, 4])
    def test_set_get(self, env_setup, nb_bridges: int):
        client, _ = env_setup

        comm_state = FakeComm.State(nb_bridges)

        def make_bridge(comm: FakeComm):
            rank = comm.Get_rank()  # or comm.rank if you have it

            return Bridge(
                comm=comm,
                arrays_metadata={"temperature": {"global_shape": (0,), "chunk_shape": (0,), "chunk_position": (rank,)}},
                wait_for_go=False,
            )

        bridges = run_on_all_ranks(lambda: FakeComm(comm_state, 0), make_bridge)

        deisa = Deisa()

        for ts in range(5):
            deisa.set("hello", "world", timestep=ts)

            res = async_map(bridges, Bridge.get, "hello", timestep=ts)
            assert wait_for(lambda: len(res) == nb_bridges)
            assert all(r == "world" for r in res)

            # a second call to get should return the same result
            res = async_map(bridges, Bridge.get, "hello", timestep=ts)
            assert wait_for(lambda: len(res) == nb_bridges)
            assert all(r == "world" for r in res)

            # without timestep, should return the full queue
            res = async_map(bridges, Bridge.get, "hello")
            assert wait_for(lambda: len(res) == nb_bridges)
            assert all(r == deque([(i, "world") for i in range(ts + 1)]) for r in res)

        async_close_bridges(bridges, 4)

    def test_set_from_sliding_window(self, env_setup):
        client, _ = env_setup
        global_grid_size = (8, 8)
        mpi_parallelism = (1, 1)

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "my_array": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                    "chunk_position": (0, 0),  # TODO
                }
            },
            wait_for_go=False,
        )

        deisa = Deisa()

        time.sleep(0.2)

        context = {"counter": 0}

        def window_callback(window: list[DeisaArray]):
            print(f"hello from window_callback. iteration={window[-1].t}", flush=True)
            context["counter"] += 1
            deisa.set("hello", "world", timestep=window[-1].t)

        deisa.register_callback(window_callback, Window("my_array", size=1), precompute=False)
        sim.generate_data("my_array", iteration=1)
        assert wait_for(lambda: context["counter"] == 1)
        assert wait_for(lambda: sim.bridges[0].get("hello", timestep=1) == "world")

        async_close_bridges(sim.bridges, 1)

    def test_deisa_array_ctor(self, env_setup):
        dask_arr = da.from_array(np.ones(1))
        deisa_array = build_deisa_array(dask_arr, 0)
        assert dask_array_element_wise_equal(dask_arr, deisa_array)

    @pytest.mark.flaky(retries=3, delay=1)
    def test_wait_for_tasks(self, env_setup):
        client, cluster = env_setup

        comm_state = FakeComm.State(4)

        def make_bridge(comm: FakeCartComm):
            rank = comm.Get_rank()  # or comm.rank if you have it

            return Bridge(
                comm=comm,
                arrays_metadata={
                    "temperature": {
                        "global_shape": (8, 8),
                        "chunk_shape": (4, 4),
                        "chunk_position": comm.Get_coords(rank),
                    }
                },
                wait_for_go=False,
            )

        bridges = run_on_all_ranks(lambda: FakeCartComm(comm_state, 0, dims=(2, 2)), make_bridge)

        deisa = Deisa()

        @deisa.register(Window("temperature", size=2))
        def cb(temperatures):
            temperatures[-1].sum().compute()

        async def _bridge_send(ts: int):
            await asyncio.gather(
                *[
                    asyncio.to_thread(
                        bridge.send,
                        "temperature",
                        np.ones(bridge.arrays_metadata["temperature"]["chunk_shape"]),
                        timestep=ts,
                    )
                    for i, bridge in enumerate(bridges)
                ]
            )

        for ts in range(5):
            asyncio.run(_bridge_send(ts))

        async def _bridge_close():
            await asyncio.gather(*[asyncio.to_thread(bridge.close, 0) for i, bridge in enumerate(bridges)])

        asyncio.run(_bridge_close())

        deisa.execute_callbacks()
        del deisa

        # 1 because of HandshakeActor
        assert len(cluster.scheduler.tasks) == 1, (
            f"Only 1 task should be left, but there are {len(cluster.scheduler.tasks)}: "
            f"{sorted(cluster.scheduler.tasks)}"
        )

    def test_multi_array_callback_consistent_iterations(self, env_setup):
        """Regression test for issue #128: missing iterations when using multiple arrays in a callback.

        When arrays arrive at different times (e.g., due to async topic handlers), the callback must not fire until all
        arrays have data for the same iteration.
        """
        client, cluster = env_setup
        global_grid_size = (8, 8)
        mpi_parallelism = (1, 1)

        sim = TestSimulation(
            client,
            mpi_parallelism=mpi_parallelism,
            arrays_metadata={
                "x": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                },
                "y": {
                    "global_shape": global_grid_size,
                    "chunk_shape": (
                        global_grid_size[0] // mpi_parallelism[0],
                        global_grid_size[1] // mpi_parallelism[1],
                    ),
                },
            },
            wait_for_go=False,
        )
        deisa = Deisa(wait_for_go=False)
        time.sleep(0.2)

        # Record iterations at which the callback actually fires
        called_iterations = []

        @deisa.register("x", "y", precompute=False)
        def cb(x_arrays, y_arrays):
            x_t = x_arrays[-1].timestep
            y_t = y_arrays[-1].timestep
            called_iterations.append((x_t, y_t))

        time.sleep(0.2)

        # Send x and y arrays for iterations 1 through 3, individually
        # to stress-test that they are not mixed across iterations
        for i in range(1, 4):
            x_data = np.random.random(global_grid_size)
            y_data = np.random.random(global_grid_size)

            x_chunk = x_data
            y_chunk = y_data

            sim.bridges[0].send("x", x_chunk, timestep=i)
            sim.bridges[0].send("y", y_chunk, timestep=i)

            assert wait_for(lambda: len(called_iterations) >= i, timeout=10), (
                f"callback was not called for iteration {i}"
            )

        # The critical check: every callback invocation must have
        # x and y at the same iteration
        for x_t, y_t in called_iterations:
            assert x_t == y_t, f"callback received inconsistent iterations: x at {x_t}, y at {y_t}"

        async_close_bridges(sim.bridges, 1)


# ---------------------------------------------------------------------------
# Deisa(export=...) integration: real construction against a live cluster
# ---------------------------------------------------------------------------
@pytest.mark.timeout(120)
@pytest.mark.xdist_group(name="serial")
class TestDeisaExportCtor:
    @pytest.fixture(scope="class")
    def env_setup_tcp_cluster(self):
        cluster = LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=True,
            dashboard_address=":0",
            worker_dashboard_address=":0",
            host="127.0.0.1",
            scheduler_port=0,
        )
        client = Client(cluster)
        client.wait_for_workers(1, timeout=20)
        yield cluster
        cluster.close()

    def test_ctor_export_inert_by_default(self, env_setup_tcp_cluster):
        """The default client is inert: no exporter, no store, no export thread, and export() is a no-op."""
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = env_setup_tcp_cluster.scheduler_address
        deisa = Deisa(wait_for_go=False)
        assert deisa._exporter is None
        assert deisa._store is None
        # No export backend thread was started (the Dask client's own machinery is not ours to count).
        assert [t.name for t in threading.enumerate() if t.name.startswith("deisa-export")] == []
        # Inert means inert: even invalid arguments do not raise (nothing is validated, nothing is recorded).
        deisa.export("not a valid key", object(), timestep=1)
        assert deisa._store is None

    def test_ctor_export_influx_appends_ilp(self, env_setup_tcp_cluster, tmp_path):
        """``export=Influx(...)`` is wired end-to-end: the constructor starts the file backend and samples land."""
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = env_setup_tcp_cluster.scheduler_address
        path = tmp_path / "deisa-metrics.inp"
        deisa = Deisa(wait_for_go=False, export=Influx(path=str(path), flush_every=1))
        try:
            assert isinstance(deisa._exporter, Influx)
            deisa.export("ctor_metric", 1.5, timestep=2)
            deisa._on_timestep_received(
                "temperature", 2, [{"chunk_position": (0, 0), "shape": (4, 4), "dtype": "float64"}]
            )
        finally:
            deisa._stop_exporter()
        lines = path.read_text().splitlines()
        assert any(line.startswith("ctor_metric,timestep=2 value=1.5 ") for line in lines), lines
        assert any(line.startswith("deisa_timestep,timestep=2,array=temperature value=2.0 ") for line in lines), lines

    def test_ctor_export_prometheus_serves_metrics(self, env_setup_tcp_cluster):
        """``export=Prometheus(...)`` binds a port at construction and serves the recorded gauges."""
        pytest.importorskip("prometheus_client")
        os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = env_setup_tcp_cluster.scheduler_address
        deisa = Deisa(wait_for_go=False, export=Prometheus(host="127.0.0.1"))
        try:
            assert isinstance(deisa._exporter, Prometheus)
            deisa.export("ctor_metric", 2.5, timestep=1)
            url = f"http://127.0.0.1:{deisa._exporter.port}/metrics"
            with urllib.request.urlopen(url, timeout=10) as response:
                body = response.read().decode()
        finally:
            deisa._stop_exporter()
        assert 'ctor_metric{array="",callback=""} 2.5' in body, body

    def test_ctor_export_string_backend_fails_fast(self):
        """A string is not a backend: the ``TypeError`` shows the constructor form (no cluster needed)."""
        with pytest.raises(TypeError, match=r"Deisa\(export=Prometheus\(\)\)"):
            Deisa(export="prometheus")  # type: ignore[arg-type]

    def test_ctor_export_rejects_a_non_exporter_object(self):
        with pytest.raises(TypeError, match="Exporter instance"):
            Deisa(export=object())  # type: ignore[arg-type]

    def test_export_parameters_are_explicit_keyword_only(self):
        """``export`` is the only export parameter: keyword-only, default ``None``, no ``export_*`` knobs."""
        parameters = inspect.signature(Deisa.__init__).parameters
        assert "export" in parameters
        assert parameters["export"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["export"].default is None
        # Every backend option lives on the exporter constructor, so no ``export_host``/``export_port``/
        # ``export_path``/``export_flush_every`` parameter may come back on ``Deisa``.
        assert [name for name in parameters if name.startswith("export")] == ["export"]
