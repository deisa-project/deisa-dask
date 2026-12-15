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

import asyncio
import collections
import logging
import threading
import time
import weakref
from typing import Any, Callable, Collection, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
from deisa.core import CallbackArgs, DeisaArray, Window
from deisa.core.interface import IDeisa
from distributed import Client, Event, Future, Queue

import dask.array as da
from deisa.dask.branch import (
    _BRANCH_KIND_PCA,
    _analyze_callback_for_branches,
    _combine_array_from_partials,
    _combine_pca_summaries,
    merge_branches,
)
from deisa.dask.constants import (
    CALLBACK_PREFIX,
    CLIENT_KEY,
    DEFAULT_SLIDING_WINDOW_SIZE,
    FEEDBACK_QUEUE_PREFIX,
    KEY_PREFIX,
    WAIT_FOR_EXECUTE_CB_EVENT,
)
from deisa.dask.export import Exporter, SampleStore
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
from deisa.dask.handshake import Handshake
from deisa.dask.precompute_analyzer import (
    NoPrecomputableReductionError,
    PrecomputeRuntimeError,
    UnsupportedReductionError,
)
from deisa.dask.utils import _PrecomputedDeisaArray, build_deisa_array, get_client, make_precomputed_view  # noqa: F401

logger = logging.getLogger(__name__)


class Deisa(IDeisa):
    Callback_id = str

    def __init__(
        self,
        feedback_queue_size: int = 1024,
        *args,
        export: Optional[Exporter] = None,
        **kwargs,
    ) -> None:
        """
        Initializes a class instance, configuring the client and setting up the necessary infrastructure for
        interactions. This includes setting up the necessary feedback queue length, performing handshake operations
        with the client, and initializing various metadata structures.

        - ``:param feedback_queue_size:`` The maximum size of the feedback queue. Defaults to 1024. - ``:type
        feedback_queue_size:`` int - ``:param args:`` Additional positional arguments passed to the initializer. -
        ``:type args:`` tuple - ``:param kwargs:`` Additional keyword arguments passed to the initializer. - ``:type
        kwargs:`` dict - ``:param export:`` Metric export backend, fully inert when ``None`` (the default: no
        threads, no store, no per-sample overhead). Either ``None`` or an
        :class:`~deisa.dask.export.base.Exporter` instance configured through its own constructor, e.g.
        ``Deisa(export=Prometheus(port=9100))`` or ``Deisa(export=Influx(path="/scratch/run17/deisa.inp"))``;
        both are importable from :mod:`deisa.dask.export`. Any other value (a string, an int, a dict...) raises
        ``TypeError``: export options are exporter parameters, not ``Deisa`` ones.
        """
        # dask.config.set({ "distributed.deploy.lost-worker-timeout": 60, "distributed.workers.memory.spill":0.97,
        # "distributed.workers.memory.target":0.95, "distributed.workers.memory.terminate":0.99 })

        # Export configuration is client-side only: never forwarded to ``get_client`` or the handshake actor.
        # Starting the exporter is the fail-fast configuration point (a bad port, an unwritable path or a missing
        # optional dependency raises out of the constructor).
        if export is None:
            self._set_exporter(None)
        elif isinstance(export, Exporter):
            self._set_exporter(export)
        else:
            raise TypeError(
                f"export= must be None or an Exporter instance, got {type(export).__name__} ({export!r}). Build "
                f"the backend with its own options instead, e.g. Deisa(export=Prometheus()) or "
                f"Deisa(export=Influx(path=...)); both are importable from deisa.dask.export."
            )

        super().__init__(feedback_queue_size, *args, **kwargs)
        # ``set_as_default=False``: Deisa uses ``self.client`` explicitly. Left as the default it would hold
        # ``dask.config["scheduler"]`` through the reconnect window and decide the scheduler for unrelated code.
        self.client: Client = get_client(timeout=kwargs.get("timeout", 10), name="deisa", set_as_default=False)
        self.feedback_queue_size = feedback_queue_size

        # blocking until all bridges are ready
        self.handshake = Handshake(self.client)
        self.handshake.deisa_ready(feedback_queue_size=feedback_queue_size, **kwargs)

        self.mpi_comm_size = self.handshake.get_nb_bridges()
        self.arrays_metadata = self.handshake.get_arrays_metadata()

        self.received_metadata = dict[str, list[dict[str, Any]]]()  # array_name: list[metadata]
        self.current_sliding_windows = {}

        self._callbacks: Dict[Deisa.Callback_id, Dict] = {}
        self._callbacks_by_array: Dict[str, Set[Deisa.Callback_id]] = {}
        self._topic_handlers: Dict[str, Callable] = {}
        self._callback_seq = 0  # unique counter
        self._tasks = set()
        # True once execute_callbacks() has run; no new callbacks may be registered after the cycle has started.
        self._execute_callbacks_called = False
        # Per-array merged branch groups. Merged and filed at registration; pruned in memory only at unregistration (an
        # actor call inside the async topic handler stalls the handler loop), re-filed at the per-cycle boundary by
        # ``execute_callbacks`` -> ``_flush_branches_to_handshake``.
        self._branch_groups: Dict[str, List[Any]] = {}
        # callback_id -> array_name -> ordered [(output_key, op_name, axis_sig, kind)] recorded at registration; the
        # topic handler builds the per-callback dispatch view from these descriptors.
        self._callback_reductions: Dict[Deisa.Callback_id, Dict[str, List[Tuple[str, str, Tuple[int, ...], str]]]] = {}

    def _set_exporter(self, exporter: Optional[Exporter]) -> None:
        """Attach and start the metric exporter — or detach it when ``exporter`` is ``None``.

        The single place that owns the export state, so the default (``export=None``) really is inert: no exporter,
        no store, no threads, and the built-in metric counters stay empty. ``exporter.start()`` is the fail-fast
        point of the exporter contract (see :class:`~deisa.dask.export.base.Exporter`), hence it is called here,
        from the constructor, rather than lazily on the first sample.

        - ``:param exporter:`` The resolved exporter, or ``None`` to disable export.
        """
        self._exporter = exporter
        self._store: Optional[SampleStore] = SampleStore() if exporter is not None else None
        # Built-in metric state: cumulative per-array/per-callback counters and the pending timestep arrivals
        # (``(array, timestep) -> monotonic arrival time``), consumed by the callback of that same timestep. The
        # topic handler (event-loop thread) and the callback threads touch this state concurrently, hence the lock.
        self._metrics_lock = threading.Lock()
        self._chunks_received: Dict[str, int] = {}
        self._bytes_received: Dict[str, int] = {}
        self._callback_exceptions: Dict[str, int] = {}
        self._timestep_arrival: "collections.OrderedDict[Tuple[str, int], float]" = collections.OrderedDict()
        if exporter is not None:
            exporter.start()

    def _stop_exporter(self) -> None:
        """Stop and detach the exporter, if any. Idempotent; never raises (the contract's log-and-degrade)."""
        # ``getattr``: ``__del__`` also runs for a Deisa whose constructor raised before the exporter existed.
        exporter = getattr(self, "_exporter", None)
        self._exporter = None
        if exporter is not None:
            exporter.stop()

    def export(self, key: str, value: Any, *, timestep: int) -> None:
        """
        Records one metric sample for the active export backend (Grafana via Prometheus or InfluxDB).

        Call this from inside an analysis callback to publish a result. The sample is automatically tagged with
        the running ``callback`` and the ``array`` that triggered it, so user keys stay flat.

        Inert when the client was built without ``export=...``: the call is a no-op (it does not even validate its
        arguments), so analysis code can call ``export`` unconditionally.

        - ``:param key:`` Metric name, matching ``[a-zA-Z_][a-zA-Z0-9_]*`` (a Prometheus metric name that is also
        an Influx measurement, so no escaping is needed downstream). - ``:param value:`` Scalar value: int, float,
        bool or a numpy scalar, coerced to float. Arrays/lists raise ``TypeError`` — reduce first. - ``:param
        timestep:`` REQUIRED keyword-only simulation timestep the value belongs to. It is never inferred: a window
        aggregate spanning several timesteps must be labelled explicitly by the user. - ``:raises ValueError:``
        ``key`` is not a valid metric name. - ``:raises TypeError:`` ``value`` is not a real scalar, or
        ``timestep`` is not an int.
        """
        if self._exporter is None:
            return
        key = validate_key(key)
        float_value = coerce_value(value)
        timestep = coerce_timestep(timestep)
        callback, array = EXPORT_CONTEXT.get()
        tags = {
            name: tag_value for name, tag_value in (("callback", callback), ("array", array)) if tag_value is not None
        }
        self._write_sample(key, float_value, timestep=timestep, tags=tags)

    def _write_sample(self, key: str, value: float, *, timestep: int, tags: Optional[Dict[str, str]] = None) -> None:
        """Write one sample to the store and hand the new records to the exporter.

        The single choke point of the write path: it degrades instead of raising (decision #5), so neither a store
        problem nor a backend failure can kill the analysis. A no-op when export is disabled.

        - ``:param key:`` Metric name. - ``:param value:`` Numeric value. - ``:param timestep:`` Simulation
        timestep the value belongs to. - ``:param tags:`` Label set (``callback``, ``array``).
        """
        store, exporter = self._store, self._exporter
        if store is None or exporter is None:
            return
        try:
            store.write(key, value, timestep=timestep, tags=tags)
            exporter.export(store)
        except Exception as e:
            logger.error(f"_write_sample: dropping sample key={key!r}: {e}", exc_info=True)

    def _on_timestep_received(self, array_name: str, timestep: int, futures_entries: Collection[Any]) -> None:
        """Record the built-in per-array metrics of one received timestep.

        Called by the topic handler when an array's event arrives (client-side only: the simulation process and
        the bridges are untouched). Records the simulation clock (``deisa_timestep``), the cumulative chunks and
        bytes received, and remembers the arrival time used by ``deisa_timestep_lag_seconds``.

        - ``:param array_name:`` Array the event is for. - ``:param timestep:`` The event's iteration. - ``:param
        futures_entries:`` The event's futures entries (one per chunk, or per chunk and reduction when
        precomputed).
        """
        if self._exporter is None:
            return
        try:
            chunks, nbytes = _payload_stats(futures_entries)
        except Exception as e:
            logger.error(f"_on_timestep_received: could not measure array={array_name!r}: {e}", exc_info=True)
            return
        with self._metrics_lock:
            # Key by ``(array, timestep)``: the next event of the same array may already arrive while the callback
            # of this one is still running (the normal pipelined case), and it must not overwrite this arrival.
            arrival_key = (array_name, timestep)
            self._timestep_arrival.pop(arrival_key, None)
            self._timestep_arrival[arrival_key] = time.monotonic()
            while len(self._timestep_arrival) > MAX_TRACKED_TIMESTEP_ARRIVALS:
                self._timestep_arrival.popitem(last=False)  # oldest unconsumed arrival (no callback ever ran)
            self._chunks_received[array_name] = self._chunks_received.get(array_name, 0) + chunks
            self._bytes_received[array_name] = self._bytes_received.get(array_name, 0) + nbytes
            total_chunks = self._chunks_received[array_name]
            total_bytes = self._bytes_received[array_name]
        tags = {"array": array_name}
        self._write_sample(METRIC_TIMESTEP, float(timestep), timestep=timestep, tags=tags)
        self._write_sample(METRIC_CHUNKS_RECEIVED, float(total_chunks), timestep=timestep, tags=tags)
        self._write_sample(METRIC_BYTES_RECEIVED, float(total_bytes), timestep=timestep, tags=tags)

    def _record_callback_completion(
        self, callback_name: str, array_name: str, timestep: int, started_at: float
    ) -> None:
        """Record a finished callback's duration, and the lag between timestep arrival and completion.

        The lag is measured against the arrival of *this* ``(array, timestep)`` event, which is consumed here, so
        a pipelined event (t+1 arriving while callback t runs) does not steal or drop either sample.

        - ``:param callback_name:`` Name of the callback that ran. - ``:param array_name:`` Array whose event
        triggered the callback. - ``:param timestep:`` The delivered timestep. - ``:param started_at:``
        ``time.monotonic()`` taken when the callback started.
        """
        if self._exporter is None:
            return
        completed_at = time.monotonic()
        with self._metrics_lock:
            arrival_at = self._timestep_arrival.pop((array_name, timestep), None)
            exceptions = self._callback_exceptions.get(callback_name, 0)
        tags = {"callback": callback_name, "array": array_name}
        self._write_sample(METRIC_CALLBACK_DURATION, completed_at - started_at, timestep=timestep, tags=tags)
        if arrival_at is not None:
            self._write_sample(METRIC_TIMESTEP_LAG, completed_at - arrival_at, timestep=timestep, tags=tags)
        # Counter baseline: the failure path only writes ``deisa_callback_exceptions_total`` when a callback
        # actually raises, so a clean run would have no such series at all and the dashboard panel would show
        # "No data". Emit the counter's current cumulative value (0 until the first failure) for every finished
        # callback, with the same ``callback``/``array`` labels as the failure path, so the series always exists.
        # The failure path still writes the incremented value for the same ``(callback, timestep)`` afterwards.
        self._write_sample(METRIC_CALLBACK_EXCEPTIONS, float(exceptions), timestep=timestep, tags=tags)

    def _record_callback_exception(self, callback_name: str, array_name: str, timestep: int) -> None:
        """Count one callback exception for ``deisa_callback_exceptions_total``.

        - ``:param callback_name:`` Name of the failing callback. - ``:param array_name:`` Array whose event
        delivered the callback. - ``:param timestep:`` The delivered timestep.
        """
        if self._exporter is None:
            return
        with self._metrics_lock:
            self._callback_exceptions[callback_name] = self._callback_exceptions.get(callback_name, 0) + 1
            total = self._callback_exceptions[callback_name]
        self._write_sample(
            METRIC_CALLBACK_EXCEPTIONS,
            float(total),
            timestep=timestep,
            tags={"callback": callback_name, "array": array_name},
        )

    @staticmethod
    def _callback_name(cb_data: Dict[str, Any], callback_id: Any) -> str:
        """Best label for a registered callback: its function name, else its callback id.

        - ``:param cb_data:`` The registered callback payload. - ``:param callback_id:`` Its id, used as fallback.
        """
        return getattr(cb_data.get("callback"), "__name__", None) or str(callback_id)

    def __del__(self):
        try:
            self._stop_exporter()
        except Exception as e:
            logger.error(f"Could not cleanly stop the metric exporter. exception={e}")
        try:
            # ``getattr``: ``__del__`` also runs for a Deisa whose constructor raised before these existed.
            if getattr(self, "client", None):
                self.client.close()
            # delete Futures
            if getattr(self, "_callbacks", None):
                for cb in self._callbacks.values():
                    for a in cb["state"].values():
                        a["window"].clear()
                del self._callbacks
        except Exception as e:
            logger.error(f"Could not cleanly close deisa. exception={e}")

    @staticmethod
    def __default_exception_handler(exception: BaseException):
        logger.error(f"Exception thrown for callback id: {exception}")

    def register(
        self,
        *callback_args: CallbackArgs,
        exception_handler: IDeisa.ExceptionHandler = __default_exception_handler,
        when: Literal["AND", "OR"] = "AND",
        precompute: bool = True,
    ) -> Callable:
        """
        Registers a callback function with specific arguments, exception handling, and conditional execution criteria.

                This function acts as a decorator that allows you to register a callback with parameters provided
                through ``callback_args``. It also handles exceptions using the ``exception_handler`` and defines the
                execution rules with ``when`` parameter.

                Supports: Default window size is 1. ``@deisa.register("arr1")`` # default window size
                ``@deisa.register("arr1", "arr2")`` # two arrays, default window size
                ``@deisa.register(Window("arr1"))`` # default window size ``@deisa.register(Window("arr1", 2))`` #
                window size 2 ``@deisa.register(Window("arr1", 2), Window("arr2", 5))`` # window size 2 for arr1 and 5
                for arr2 ``@deisa.register(Window("arr1", 2), Window("arr2", 5), "arr3")`` # window size 2 for arr1 and
                5 for arr2, default window size for arr3

                Every callback is automatically analyzed for dask reduction operations (sum, mean, std, var, max, min,
                prod) which are executed locally on each bridge before scatter to reduce network transfer. Precompute
                analysis is always attempted (the default), and any callback that cannot be precomputed (no reductions,
                or a reduction that depends on another reduction's output) raises at registration time. Use
                ``precompute=False`` to skip the analysis with a warning and fall back to the legacy full-chunk scatter
                path.

                Branch filing contract: registration merges branches in memory and files them with the handshake actor
                immediately (required: a bridge on the wait_for_go=False path fetches lazily on its first send()).
                ``unregister_callback`` prunes memory only; the pruned set is re-filed at the per-cycle boundary by
                ``execute_callbacks()`` (which always flushes before unblocking the bridges). Callbacks registered
                without a subsequent ``execute_callbacks()`` still reach the bridges via the immediate
                registration-time filing.

        - ``:param callback_args:`` Variable-length arguments representing callback-specific parameters. - ``:param
        exception_handler:`` Optional exception handler to manage errors during callback execution. Defaults to
        ``__default_exception_handler``. - ``:param when:`` Specifies the conditional logic for triggering the
        callback. Can be 'AND' or 'OR'. Defaults to 'AND'. - ``:param precompute:`` If False, skip precompute analysis
        with a warning and use the full-chunk scatter path. Defaults to True (analysis is required). - ``:return:`` A
        callable that wraps the provided callback with the configured parameters and logic. - ``:rtype:`` Callable
        """

        def decorator(callback: IDeisa.Callback) -> IDeisa.Callback:
            return self.register_callback(
                callback,
                *callback_args,
                exception_handler=exception_handler,
                when=when,
                precompute=precompute,
            )

        return decorator

    def register_callback(
        self,
        callback: IDeisa.Callback,
        *callback_args: CallbackArgs,
        exception_handler: IDeisa.ExceptionHandler = __default_exception_handler,
        when: Literal["AND", "OR"] = "AND",
        precompute: bool = True,
    ) -> Callable:
        """
        Registers a callback function with specific arguments, exception handling, and conditional execution
        criteria. This function allows you to register a callback with parameters provided through
        ``callback_args``. It also handles exceptions using the ``exception_handler`` and defines the execution
        rules with ``when`` parameter. Supports: Default window size is 1. ``@deisa.register("arr1")`` #
        default window size ``@deisa.register("arr1", "arr2")`` # two arrays, default window size
        ``@deisa.register(Window("arr1")) `` # default window size ``@deisa.register(Window("arr1", 2))`` #
        window size 2 ``@deisa.register(Window("arr1", 2), Window("arr2", 5))`` # window size 2 for arr1 and 5
        for arr2 ``@deisa.register(Window("arr1", 2), Window("arr2", 5), "arr3")`` # window size 2 for arr1 and
        5 for arr2, default window size for arr3

        - ``:param callback:`` Callback function to register. - ``:param callback_args:`` Variable-length
        arguments representing callback-specific parameters. - ``:param exception_handler:`` Optional exception
        handler to manage errors during callback execution. - ``:param when:`` Specifies the conditional logic
        for triggering the callback. Can be 'AND' or 'OR'. - ``:param precompute:`` If False, skip precompute
        analysis with a warning and send the full data to workers. - ``:return:`` A callable that wraps the
        provided callback with the configured parameters and logic.
        """
        logger.debug(f"register_callback: callback={callback}, callback_args={callback_args}")
        if not callback_args:
            raise TypeError("register_callback requires at least one array name or a list of Window(name, window_size)")

        parsed: List[Window] = []

        for arg in callback_args:
            if isinstance(arg, str):
                parsed.append(Window(arg, size=DEFAULT_SLIDING_WINDOW_SIZE))
            elif isinstance(arg, Window):
                parsed.append(arg)
            else:
                raise TypeError("callback_args must be str or tuple")

        callback_id = self._register_callback_impl(
            callback, parsed, exception_handler=exception_handler, when=when, precompute=precompute
        )
        callback.callback_id = callback_id
        return callback

    def _register_callback_impl(
        self,
        callback: IDeisa.Callback,
        parsed: List[Window],
        exception_handler: IDeisa.ExceptionHandler,
        when: Literal["AND", "OR"],
        precompute: bool = True,
    ) -> Callback_id:

        if when not in ("AND", "OR"):
            raise ValueError("when must be 'AND' or 'OR'")

        for array_name, _ in parsed:
            if array_name not in self.arrays_metadata:
                raise ValueError(f"unknown array name: {array_name}")

        array_names = [w.name for w in parsed]
        callback_id = self.__next_callback_id()

        logger.debug(f"_register_callback_impl: register callback_id={callback_id}")

        if self._execute_callbacks_called:
            raise PrecomputeRuntimeError(
                "Cannot register new callbacks after execute_callbacks() has been called. "
                "All callbacks must be registered before the computation cycle starts."
            )

        # per-callback state
        callback_state = {
            arr_name: {"window": collections.deque(maxlen=ws), "changed": False, "last_iteration": None}
            for arr_name, ws in parsed
        }

        # NOTE: ``self._callbacks[callback_id]`` is written at the END of this method, only after the analysis and topic
        # subscription succeed. Writing it earlier left a half-registered entry behind when the analysis raised: the id
        # stayed unreachable via ``unregister_callback`` and ``callback.callback_id`` was never set.

        # Analyze all registered arrays together (single pass, not per-array loop). The method takes the full {name:
        # stub} dict so cross-array callbacks (e.g. cb(temperature, pressure)) are handled in one analysis.

        # ``precompute=False`` is the explicit opt-out of precompute: skip the analysis entirely and fall back to the
        # full-chunk scatter path. This is the documented contract (see ``register``) and what the
        # test_no_precompute_worker_sees_full_chunk test expects.

        if not precompute:
            logger.warning(
                f"_register_callback_impl: callback {callback.__name__!r} registered "
                f"with precompute=False -- skipping precompute analysis; the bridge will "
                f"use the legacy full-chunk scatter path."
            )
        else:
            # Single analysis pass over the arrays THIS callback is registered on, in registration order: the analyzer
            # binds the callback's parameters positionally to that mapping, so handing it the client's whole
            # ``arrays_metadata`` would analyse a single-array callback against every announced array -- attributing its
            # reductions to whichever array came first (``temperature`` in a temperature+pressure run) and leaving the
            # array it was actually registered on without branches. Each BranchSpec carries its source array
            # (``input_name``); branches are grouped per array in memory, so each bridge fetches only its own array's
            # branches (filed per cycle by ``execute_callbacks``).
            branches = _analyze_callback_for_branches(
                callback, {name: self.arrays_metadata[name] for name in array_names}
            )
            if not branches:
                logger.debug(
                    f"_register_callback_impl: callback {callback.__name__!r} produced no precomputable branches "
                    f"for any of the registered arrays {array_names!r}."
                    f"Without branches, the bridge falls back to scattering the FULL chunk to the dask workers only "
                    f"when analysis is skipped (register with precompute=False; the analyzer is not run for that "
                    f"callback). With precompute=True there is no fallback: registration raises, because the "
                    f"precompute path requires at least one chunk-local reduction."
                )
                raise NoPrecomputableReductionError(
                    f"Callback {callback.__name__!r} produced no precomputable reductions for any of the "
                    f"registered arrays {array_names!r}."
                    f"The precompute path requires at least one chunk-local reduction. To run the callback on the "
                    f"full-chunk scatter path, redesign the callback to use a single dask reduction (sum, mean, var, "
                    f"std, min, max, prod) and avoid expressions whose reduction depends on another reduction's output."
                )
            # Refuse non-direct reductions: a reduction over a pointwise chain or slice ((arr*arr).sum(),
            # arr[2:5].sum()) cannot be reconstructed on the callback side -- delivery would compute the reduction of
            # the WRONG input. Loud refusal beats a silent wrong value.
            for b in branches:
                if not b.deliver_direct:
                    raise UnsupportedReductionError(
                        f"Callback {callback.__name__!r}: cannot precompute reduction {b.output_key!r} "
                        f"(op {b.op_name or '<unknown>'!r} on array {b.input_name!r}): the reduction input is "
                        f"not the registered array chunk itself -- it is a pointwise chain or slice (e.g. "
                        f"(arr*arr).sum() or arr[2:5].sum()), which the precompute delivery path cannot "
                        f"reconstruct correctly on the callback side. Register a plain arr.<op>() reduction "
                        f"or use precompute=False."
                    )
            # Group branches by source array and merge with previously registered callbacks' branches (identical
            # signature -> shared single branch; distinct reductions coexist). Merging/pruning is in-memory only: filing
            # happens in ``execute_callbacks`` -> ``_flush_branches_to_handshake``, never inside a running event handler
            # (an actor call there stalls the handler loop).
            by_array: Dict[str, List[Any]] = {}
            for b in branches:
                by_array.setdefault(b.input_name, []).append(b)
            for arr_name, group in by_array.items():
                merged = merge_branches(self._branch_groups.get(arr_name, []), group)
                self._branch_groups[arr_name] = merged
            # File the merged set with the handshake actor right away: a bridge on the wait_for_go=False path fetches
            # lazily on its FIRST send(), which can happen long before the next execute_callbacks() cycle.
            self._flush_branches_to_handshake()
            # Record per-callback reduction descriptors (key, op, reduction axes, kind) for the topic handler's
            # dispatch view. ``reduction_axes`` is the branch builder's recorded value, NOT a re-normalization of
            # ``chunk_axis``: a chunk axis is partial even for window reads whose runtime reduction is full.
            descriptors: Dict[str, List[Tuple[str, str, Tuple[int, ...], str]]] = {}
            for b in branches:
                desc = (b.output_key, b.op_name, b.reduction_axes, b.output_kind)
                if desc not in descriptors.setdefault(b.input_name, []):
                    descriptors[b.input_name].append(desc)
            self._callback_reductions[callback_id] = descriptors

        # create the topic handler and subscribe for EVERY array in a callback (both precompute=True and
        # precompute=False paths. With precompute=False the bridge still needs the topic subscription to receive data
        # and fire the callback on the full-chunk path).
        for array_name in array_names:
            self._callbacks_by_array.setdefault(array_name, set()).add(callback_id)
            if array_name not in self._topic_handlers:
                handler = self._make_topic_handler(array_name)
                self._topic_handlers[array_name] = handler
                logger.debug(f"_register_callback_impl: subscribe_topic() {array_name}")
                self.client.subscribe_topic(array_name, handler)

        # Register the callback payload only after every step that can raise (analysis, branch filing, subscription) has
        # succeeded.
        self._callbacks[callback_id] = {
            "callback": callback,
            "when": when,
            "exception_handler": exception_handler,
            "array_names": array_names,
            "state": callback_state,
        }

        return callback_id

    def _prune_branches(self, array_name: str) -> None:
        # Recompute the per-array branch set from the remaining registered callbacks (otherwise a later registration
        # collides with the stale (output_key, signature) at merge_branches). Deliberately does NOT re-file the
        # handshake actor: unregistering can run INSIDE the async topic handler, where an actor call stalls the handler
        # loop; the pruned set is filed by the next ``_flush_branches_to_handshake``.
        descriptors: Dict[str, List[Tuple[str, str, Tuple[int, ...], str]]] = {}
        for cid in self._callbacks_by_array.get(array_name, ()):
            for arr, descs in self._callback_reductions.get(cid, {}).items():
                if arr == array_name:
                    descriptors.setdefault(arr, []).extend(descs)

        wanted_keys = {d[0] for d in descriptors.get(array_name, [])}
        if not wanted_keys:
            self._branch_groups.pop(array_name, None)
            return
        remaining = [b for b in self._branch_groups.get(array_name, []) if b.output_key in wanted_keys]
        self._branch_groups[array_name] = remaining

    def unregister_callback(self, callback_id: Callback_id) -> None:
        # also accept a decorated callback function, which stores its id in .callback_id
        callback_id = getattr(callback_id, "callback_id", callback_id)
        cb_data = self._callbacks.pop(callback_id, None)
        if cb_data is None:
            return

        self._callback_reductions.pop(callback_id, None)

        for array_name in cb_data["array_names"]:
            s = self._callbacks_by_array.get(array_name)
            if s:
                s.discard(callback_id)
                if not s:
                    del self._callbacks_by_array[array_name]
            # Prune unconditionally for every array the callback touched: the dead callback's branch must leave
            # _branch_groups and the handshake actor even if other callbacks remain registered.
            self._prune_branches(array_name)

    def set(self, key: str, value: Any, timestep: int) -> None:
        """
        Sets a value in a queue for a given key, associating it with a specific timestep. This action is intended to
        store feedback or other time-specific data for the provided key.

        - ``:param key:`` The identifier for which the value is to be set. - ``:type key:`` str - ``:param value:`` The
        value to be stored, associated with the key and timestep. - ``:type value:`` Any - ``:param timestep:`` The
        timestamp that corresponds to when the value is set. - ``:type timestep:`` int - ``:return:`` None
        """
        logger.debug(f"set() key={key}, value={value}, timestep={timestep}")

        q = Queue(f"{FEEDBACK_QUEUE_PREFIX}{key}", client=self.client, maxsize=self.feedback_queue_size)

        # TODO: consistency check -- reject an out-of-order or duplicate timestep here once feedback ordering semantics
        # are settled.

        value = (timestep, value)
        q.put(value)

    def _flush_branches_to_handshake(self) -> None:
        """File every array's current branch set with the handshake actor.

        Called by ``register_callback`` (a bridge on the wait_for_go=False path fetches lazily on first send(),
        possibly before the next cycle) and by ``execute_callbacks`` (before the bridges are unblocked).
        ``unregister_callback`` never files: an actor call inside the async topic handler stalls the handler loop. The
        pruned state is filed at the next flush point.
        """
        for arr_name, branches in self._branch_groups.items():
            self.handshake.set_task_branches(arr_name, branches)

    def execute_callbacks(self) -> None:
        """
        Executes a series of callbacks and waits for necessary processes to finish.

                This method handles the execution of callbacks related to bridges and their completion while also
                ensuring the orchestration of subsequent tasks. It is responsible for unblocking bridges and waiting
                for dependencies to signal completion.

                This is also the branch-filing boundary for unregistration: the pruned branch sets (pruned in memory by
                ``unregister_callback``) are re-filed to the handshake actor here, once per cycle, before the bridges
                see them. - ``:param self:`` The instance of the class invoking this method. - ``:return:`` None
        """
        logger.info("execute_callbacks()")

        # Snapshot the pruned/merged branch sets into the handshake actor before unblocking the bridges: from their
        # point of view the branch state is static for the whole cycle.
        self._flush_branches_to_handshake()

        # From this point on the bridge contract is sealed: no new callbacks may be registered and no new branches will
        # be filed.
        self._execute_callbacks_called = True

        logger.info("Bridges are ready, unblock bridges")
        Event(WAIT_FOR_EXECUTE_CB_EVENT, client=self.client).set()

        logger.info("execute_callbacks() waiting for bridges")
        self.handshake.wait_for_bridges_to_finish()

        # wait for analysis to be finish
        def _check_deisa_tasks(dask_scheduler):
            """
            Analyzes the tasks on the Dask scheduler to determine the number of tasks that are strings that do not
            start with the deisa task prefix.
            """
            tasks = [
                task
                for task in dask_scheduler.tasks
                if isinstance(task, str)
                # Note: This may be an issue if the Dask scheduler is used by multiple users
                if not task.startswith(KEY_PREFIX)
            ]
            return len(tasks)

        while (nb_running_tasks := self.client.run_on_scheduler(_check_deisa_tasks)) > 0:
            logger.info(f"execute_callbacks() waiting for {nb_running_tasks} tasks to finish")
            time.sleep(1)

        # Wait for every callback to finish. The double sleep(0) recheck flushes any topic messages that are still
        # queued on the client loop into handlers -> tasks before confirming the set is stably empty.
        async def _drain_callback_tasks():
            while True:
                await asyncio.sleep(0)
                if not self._tasks:
                    await asyncio.sleep(0)
                    if not self._tasks:
                        break

        self.client.sync(_drain_callback_tasks)

        logger.info("execute_callbacks() done")

    def _make_topic_handler(self, array_name):
        # use a weak reference to avoid circular references.
        weak_self = weakref.ref(self)

        async def topic_handler(event):
            _weak_self = weak_self()
            if _weak_self is None:
                logger.error(f"topic_handler: weak_self is None, array_name={array_name}")
                raise RuntimeError("weak_self is None")
            try:
                _, payload = event

                logger.debug(f"topic_handler: array_name={array_name}, payload={payload}")

                iteration = payload["iteration"]
                futures = [{**d, "future": Future(d["future"], client=_weak_self.client)} for d in payload["futures"]]

                _weak_self.__update_futures_ownership(futures)

                # Built-in metrics for this array's timestep arrival (no-op unless export is enabled).
                _weak_self._on_timestep_received(array_name, iteration, futures)

                precomputed = payload.get("precomputed")
                if precomputed:
                    # Precompute path: one ``futures`` entry per (bridge, reduction); group by ``output_key`` and
                    # dispatch on kind:
                    # - scalar FULL: ``da.stack`` partials; the callback's reduction combines them via dask's graph.
                    # - scalar AXIS: two-phase combine folds red grid levels, concatenates kept levels.
                    #                mean/moment: ``{n, total[, M]}`` dict blobs; two-phase combine calls
                    #                ``mean_agg``/``moment_agg`` and delivers the FINAL value
                    #                (not a re-.var()-able (1,1) array).
                    by_reduction: Dict[str, List[Any]] = {}
                    for f in futures:
                        by_reduction.setdefault(f["output_key"], []).append(f)
                    metadata = _weak_self.arrays_metadata[array_name]
                    array_ndim = len(metadata.get("global_shape", ())) if metadata.get("global_shape") else None
                    # The chunk grid is whatever positions the event actually reports. With an uneven chunk
                    # distribution ``global_shape // chunk_shape`` is wrong -- the merged metadata keeps ONE bridge's
                    # own chunk shape -- so the extent is never derived from it. One entry per (bridge, reduction)
                    # repeats a bridge's position, hence the distinct view.
                    observed_positions = {tuple(int(v) for v in f["chunk_position"]) for f in futures}
                    if len(observed_positions) == 1 and any(len(p) > 1 for p in by_reduction.values()):
                        # Several partials, one position: the metadata describes no multi-bridge layout at all.
                        # Guessing a uniform grid from it could silently deliver a wrong array, so refuse loudly.
                        claimed = max(len(p) for p in by_reduction.values())
                        raise ValueError(
                            f"{claimed} bridge partial(s) claim the same chunk position "
                            f"{next(iter(observed_positions))}: chunk positions are explicit and must be distinct; "
                            "the gather metadata is inconsistent."
                        )
                    grid_extent = _grid_extent_from_positions(observed_positions)
                    grid_size = int(np.prod(grid_extent)) if grid_extent is not None else None
                    combined_by_key: Dict[str, Any] = {}
                    for output_key, partial_futures in by_reduction.items():
                        kind = partial_futures[0].get("kind", "scalar")
                        finalize = partial_futures[0].get("finalize")
                        partial_shape = partial_futures[0]["shape"]
                        partial_dtype = partial_futures[0]["dtype"]
                        # Reduction geometry of the DELIVERED array: the branch's recorded runtime reduction axes, NOT
                        # the stub's chunk axis. The two differ exactly for a window read (``latest = window[-1]``):
                        # the stub's chunk stage reduces a single tier axis (its getitem stands for the frame pick,
                        # not for a data slice), while the callback's reduction runs over the whole delivered array,
                        # i.e. over ALL data axes. Combining with the chunk axis folded only that one tier axis and
                        # delivered an axis partial ((64,) instead of a 0-dim scalar), which broke every downstream
                        # ``float(latest.mean().compute())`` with "only 0-dimensional arrays can be converted".
                        spec = _weak_self._branch_spec_for(array_name, output_key)
                        reduction_axes_hint = (
                            spec.reduction_axes if spec is not None else partial_futures[0].get("chunk_axis")
                        )
                        op_name = partial_futures[0].get("op_name")
                        # Every bridge must ship its partial for every reduction. A missing partial silently corrupts
                        # the combined result (stacks shrink, n-totals lose a bridge). Refuse loudly.
                        if grid_size is not None and len(partial_futures) != grid_size:
                            raise PrecomputeRuntimeError(
                                f"topic_handler: array {array_name!r} reduction {output_key!r}: expected "
                                f"{grid_size} bridge partial(s) (grid {grid_extent}) but received "
                                f"{len(partial_futures)}. A bridge dropped or failed a branch; refusing to "
                                f"deliver a corrupted reduction."
                            )
                        if kind == "pca":
                            # Bridge-side PCA: each bridge already summarized ITS OWN chunk, so the tree below consumes
                            # summaries only. The root is where n_components/whiten are applied -- never on a bridge --
                            # so what the callback receives is the exact pooled PCA, truncated to the requested
                            # components at the last possible moment.
                            combined_by_key[output_key] = _combine_pca_summaries(
                                partial_futures,
                                config=(dict(spec.summary_config) if spec is not None else {}),
                            )
                        elif kind == "scalar" and _weak_self._is_full_reduction(array_name, output_key):
                            # Full scalar reduction: stack per-bridge partials along a new axis so the callback's
                            # reduction combines them via dask's natural graph.
                            sorted_partials = sorted(partial_futures, key=lambda p: tuple(p["chunk_position"]))
                            blocks = [
                                da.from_delayed(p["future"], shape=partial_shape, dtype=partial_dtype)
                                for p in sorted_partials
                            ]
                            if len(blocks) == 1:
                                combined_by_key[output_key] = blocks[0]
                            else:
                                combined_by_key[output_key] = da.stack(blocks)
                        elif kind in ("mean", "moment") or kind == "scalar":
                            # Dict blobs or plain-array axis partials: the two-phase combine folds red levels and
                            # concatenates kept levels; pass the grid extent and global shape so shape errors are loud.
                            combined_by_key[output_key] = _combine_array_from_partials(
                                partial_futures,
                                kind=kind,
                                finalize=finalize,
                                reduction_axes_hint=reduction_axes_hint,
                                array_ndim=(
                                    array_ndim if array_ndim is not None else len(partial_futures[0]["chunk_position"])
                                ),
                                op_name=op_name,
                                global_shape=(
                                    tuple(metadata.get("global_shape", ())) if metadata.get("global_shape") else None
                                ),
                                grid_extent=grid_extent,
                            )
                        else:
                            raise PrecomputeRuntimeError(
                                f"topic_handler: unknown precompute kind {kind!r} for {output_key}, refusing to deliver"
                            )
                    # Every combined array must stay alive for the callback(s) that hold it. The pca
                    # entry is a DeliveredPCA, not a dask array, and has no shape to persist, so it is skipped here: its
                    # per-bridge LEAF futures are already retained by __update_futures_ownership, and the merge tree is
                    # rebuilt on demand from those same keys each time a callback fits it.
                    _persistable = [c for c in combined_by_key.values() if isinstance(c, da.Array)]
                    if _persistable:
                        _weak_self.client.persist(_persistable)
                    logger.debug(
                        f"topic_handler: precompute path produced {len(combined_by_key)} reduction chunk(s) "
                        f"with shapes {[c.shape for c in _persistable]}"
                    )
                    # Per-callback dispatch view: each callback sees its OWN combined array; the view rejects unrecorded
                    # calls.
                    views = _weak_self._build_callback_views(array_name, iteration, combined_by_key)
                else:
                    views = {}
                    # Full-chunk path: ``futures`` carries one entry per bridge with that bridge's OWN chunk shape and
                    # chunk position, so each piece is placed by its own metadata -- an uneven chunk distribution
                    # gives the pieces different shapes and only their positions say where each one goes.
                    darr = _weak_self.__tile_dask_blocks(
                        futures, _weak_self.arrays_metadata[array_name]["global_shape"]
                    )
                    # tell the scheduler that gc must *not* collect the futures used by this dask array
                    _weak_self.client.persist(darr)

                # dispatch to interested callbacks
                for callback_id in list(_weak_self._callbacks_by_array.get(array_name, [])):
                    cb_data = _weak_self._callbacks.get(callback_id)
                    if cb_data is None:
                        continue

                    if array_name not in cb_data["state"]:
                        continue

                    if precomputed:
                        cb_darr = views.get(callback_id)
                        if cb_darr is None:
                            # This callback has no precomputed reduction for this array (its branches are all on another
                            # array): nothing to deliver here.
                            continue
                    else:
                        cb_darr = darr

                    try:
                        _weak_self._process_callback(callback_id, cb_data, array_name, cb_darr, iteration)
                    except Exception as e:
                        _weak_self._handle_callback_exception(
                            callback_id, cb_data, e, array_name=array_name, timestep=iteration
                        )

            except Exception as e:
                logger.error(f"topic_handler: topic handler error array_name={array_name}, e={e}")

        return topic_handler

    def _branch_spec_for(self, array_name: str, output_key: str) -> Optional[Any]:
        """Return the registered :class:`BranchSpec` for ``output_key`` on ``array_name``, or ``None``.

        ``self._branch_groups[array_name]`` is the merged spec list filed at registration time; it is the single
        source of truth for per-reduction metadata.
        """
        for spec in self._branch_groups.get(array_name, []):
            if spec.output_key == output_key:
                return spec
        return None

    def _is_full_reduction(self, array_name: str, output_key: str) -> bool:
        """Whether the recorded reduction for ``output_key`` collapses the WHOLE array (full reduction).

        Read from the registered :class:`BranchSpec`'s ``reduction_axes`` (``()`` = full reduction). Unregistered
        keys return ``False`` -- without a spec there is no basis for the stack-based delivery path, and the
        combine/dispatch machinery raises on the unregistered case anyway.
        """
        spec = self._branch_spec_for(array_name, output_key)
        return spec is not None and spec.reduction_axes == ()

    def _build_callback_views(self, array_name: str, iteration: int, combined_by_key: Dict[str, Any]) -> Dict[str, Any]:
        """Build the per-callback dispatch view for this array's event.

        A callback that registered reductions on ``array_name`` receives a ``_PrecomputedDeisaArray`` whose signature
        map routes ITS OWN reduction calls to the combined array the analyzer recorded for that callback and that
        reduction. Callbacks whose branches all live on other arrays get no view here (nothing to deliver).
        """
        views: Dict[str, Any] = {}
        registered_shape = tuple(self.arrays_metadata.get(array_name, {}).get("global_shape", ()) or ())
        registered_ndim = len(registered_shape)
        for callback_id in list(self._callbacks_by_array.get(array_name, [])):
            descriptors = self._callback_reductions.get(callback_id, {}).get(array_name)
            if not descriptors:
                # No precomputed reduction of this callback reads this array.
                continue
            signatures: Dict[Tuple[str, Tuple[int, ...]], Any] = {}
            reapply: Set[Tuple[str, Tuple[int, ...]]] = set()
            pca_summary = None
            first = None
            for output_key, op_name, reduction_axes, kind in descriptors:
                array = combined_by_key.get(output_key)
                if array is None:
                    raise PrecomputeRuntimeError(
                        f"_build_callback_views: callback {callback_id!r} recorded reduction {output_key!r} "
                        f"(op {op_name!r}, axes {reduction_axes!r}) on array {array_name!r} but the topic event "
                        f"carried no partials for it (delivered keys: {sorted(combined_by_key)}). "
                        f"Refusing to deliver a callback with a missing reduction."
                    )
                if kind == _BRANCH_KIND_PCA:
                    # The merged in-situ summary. Attached to the view rather than routed through the signature
                    # map: the callback consumes it via MergeablePCA().fit(<view>), not via a reduction-signature
                    # lookup, so it must not be reachable as if it were an already-final combined array.
                    pca_summary = array
                    continue
                sig = (op_name, reduction_axes)
                if sig not in signatures:
                    signatures[sig] = array
                if kind == "scalar" and reduction_axes == ():
                    reapply.add(sig)
                if first is None:
                    first = array
            if pca_summary is not None and not signatures:
                # A PCA-only callback has no combined reduction to use as the view's carrier array, so build the
                # placeholder below instead of refusing to deliver a callback that is perfectly precomputable.
                first = self._pca_carrier_array(array_name)
            elif first is None:
                continue
            views[callback_id] = make_precomputed_view(
                first,
                t=iteration,
                signatures=signatures,
                reapply=reapply,
                registered_ndim=registered_ndim,
                pca_summary=pca_summary,
                # The REGISTERED shape, never the carrier's own: a PCA-only carrier is a one-element placeholder whose
                # shape[-1] is 1 for every array, so the estimator reading it would declare d=1 and refuse every real
                # fit. This is the registered metadata the callback was written against.
                registered_shape=registered_shape,
            )
        return views

    def _pca_carrier_array(self, array_name: str) -> da.Array:
        """A one-element zero array used ONLY as the ``DeisaArray`` carrier for a PCA-only dispatch view.

        The PCA path delivers a merged :class:`~deisa.analysis.PCASummary`, not array data, yet
        :func:`~deisa.dask.utils.make_precomputed_view` instantiates its view from a real ``da.Array`` (whose ``dask``
        graph, ``chunks``, ``dtype`` and ``shape`` the ``DeisaArray`` constructor reads). This is that array.

        It carries no field data: one element, allocated at view-build time, never fetched from the bridge, and never
        readable as the array the callback asked about. The callback must not read it -- the precompute contract does
        not deliver the field, which is the whole point of the feature -- and the estimator takes the summary from
        ``_deisa_pca_summary``, never from this.

        Its ``shape`` is therefore NOT a source of truth about ``d``: every axis is 1, so an estimator that read
        ``shape[-1]`` would declare a 1-feature array and refuse every real fit. The registered ``global_shape`` is
        delivered alongside it (``registered_shape=``), which is where ``d`` is read from.

        - ``:param array_name:`` The registered array the PCA was requested on, used for the metadata and the task name.
        """
        meta = self.arrays_metadata.get(array_name, {})
        ndim = len(meta.get("global_shape", ())) or 1
        shape = (1,) * ndim
        return da.zeros(shape, chunks=shape, dtype=np.float64, name=f"deisa-pca-carrier-{array_name}")

    def _process_callback(self, callback_id, cb_data, array_name: str, darr: da.Array | DeisaArray, iteration: int):
        state = cb_data["state"]
        callback_name = self._callback_name(cb_data, callback_id)

        # Update the sliding window for the modified array.
        entry = state[array_name]
        if entry["last_iteration"] is not None and iteration < entry["last_iteration"]:
            raise ValueError(
                f"callback {callback_id}: array {array_name} received iteration "
                f"{iteration} which is before last seen iteration "
                f"{entry['last_iteration']}. Iterations must be monotonically increasing."
            )
        entry["window"].append(darr if isinstance(darr, DeisaArray) else build_deisa_array(darr, iteration))
        entry["changed"] = True
        entry["last_iteration"] = iteration

        ordered_array_names = cb_data["array_names"]

        def _call_callback():
            windows = [list(state[name]["window"]) for name in ordered_array_names]

            # Save the current head of each deque so we know whether it can be safely discarded once the callback
            # completes. This must be done *BEFORE* the callback is run as another callback may modify the window.
            pre_cb_exec_info = [
                (window[0], len(window) == state[name]["window"].maxlen)
                for window, name in zip(windows, ordered_array_names)
            ]

            async def _run():
                def _invoke_callback():
                    # Scope it: bare ``.compute()`` must hit the client owning the delivered futures, else a foreign
                    # client releases the scatter keys mid-callback; ``as_current`` is context-local, restores on exit.
                    # The export context is set for the same reason: ``Deisa.export`` tags the user's samples with
                    # the running callback and the array that triggered it, without the callback plumbing any of it.
                    # Guarded on the exporter so ``export=None`` really adds nothing to the callback path (no
                    # ContextVar set/reset, no clock reads).
                    token = EXPORT_CONTEXT.set((callback_name, array_name)) if self._exporter is not None else None
                    started_at = time.monotonic() if token is not None else 0.0
                    try:
                        with self.client.as_current():
                            cb_data["callback"](*windows)
                    finally:
                        if token is not None:
                            EXPORT_CONTEXT.reset(token)
                            self._record_callback_completion(callback_name, array_name, iteration, started_at)

                try:
                    await asyncio.to_thread(_invoke_callback)
                except Exception as ex:
                    self._handle_callback_exception(callback_id, cb_data, ex, array_name=array_name, timestep=iteration)

            def _free_windows(_):
                for name, (first_elem, was_full) in zip(ordered_array_names, pre_cb_exec_info):
                    dq = state[name]["window"]
                    if was_full and dq and dq[0] is first_elem:
                        dq.popleft()

            task = asyncio.create_task(_run())
            task.add_done_callback(self._tasks.discard)
            task.add_done_callback(_free_windows)
            self._tasks.add(task)

        if cb_data["when"] == "OR":
            _call_callback()
            entry["changed"] = False

        else:  # AND
            # Verify all arrays arrived at the same iteration before calling
            iterations = {state[name]["last_iteration"] for name in ordered_array_names}
            if (
                all(state[name]["changed"] for name in ordered_array_names)
                and len(iterations) == 1
                and None not in iterations
            ):
                _call_callback()

                for name in ordered_array_names:
                    state[name]["changed"] = False

    def _handle_callback_exception(self, callback_id, cb_data, ex, *, array_name: str = "", timestep: int = 0):
        # Count the exception first: the exception handler itself may unregister the callback.
        self._record_callback_exception(self._callback_name(cb_data, callback_id), array_name, timestep)
        try:
            handler = cb_data["exception_handler"]
            if handler:
                handler(ex)
        except BaseException:
            logger.info(f"Exception in exception handler. Unregistering callback_id={callback_id}")
            self.unregister_callback(callback_id)

    def __update_futures_ownership(self, futures: Collection[Any]):
        keys = [p["future"].key for p in futures]
        # tell scheduler that my client is using these futures
        self.client._send_to_scheduler({"op": "client-desires-keys", "keys": keys, "client": self.client.id})
        # tell scheduler that deisa client no longer needs the futures
        self.client._send_to_scheduler({"op": "client-releases-keys", "keys": keys, "client": CLIENT_KEY})

    def __next_callback_id(self):
        self._callback_seq += 1
        return f"{CALLBACK_PREFIX}{self._callback_seq}"

    @staticmethod
    async def __get_all_chunks(q: Queue, mpi_comm_size: int, timeout=None) -> list[tuple[dict, Future]]:
        """This will return a list of tuples (metadata, data_future) for all chunks in the queue."""
        try:
            res = []
            for _ in range(mpi_comm_size):
                res.append(q.get(timeout=timeout))
            return await asyncio.gather(*res)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Timeout reached while waiting for chunks in queue '{q.name}'.")

    @staticmethod
    def __tile_dask_blocks(pieces: list[dict], global_shape: tuple[int, ...]) -> da.Array:
        """Tile one full chunk per MPI bridge into a single Dask array, placing each piece by its own position.

        A piece is one entry of a topic event's ``futures``, so it carries its own ``future``, ``shape``, ``dtype``
        and ``chunk_position``: the metadata travels with the future and placement never depends on the order the
        pieces arrived in. Chunks of DIFFERENT shapes (an uneven MPI chunk distribution) tile correctly because each
        data axis' block sizes are read off the pieces' positions and ``da.block`` concatenates the uneven result.
        Uniform grids remain the common case and behave exactly as before.

        Positions are explicit and never guessed: a full-chunk gather carries exactly one piece per chunk, so two
        pieces claiming the same position mean the gather metadata is inconsistent. Such positions describe no layout
        (a single ``chunk_position`` declared array-wide) and inferring a uniform grid from them could silently tile a
        wrong array, so they are rejected instead.

        - ``:param pieces:`` The topic event's ``futures`` entries, one per MPI chunk, each carrying ``future``,
        ``shape``, ``dtype`` and ``chunk_position``. ``:param global_shape:`` Shape of the full array to reconstruct.
        ``:return:`` The reconstructed ``dask.array.Array``. ``:rtype:`` dask.array.Array
        """
        if not pieces:
            raise ValueError("No blocks provided.")

        ndim = len(pieces[0]["shape"])

        if len(global_shape) != ndim:
            raise ValueError("global_shape must have the same number of dimensions as blocks.")

        if ndim == 0:
            if len(pieces) != 1:
                raise ValueError(f"No tiling possible for a 0-dimensional array: got {len(pieces)} blocks.")
            return da.from_delayed(pieces[0]["future"], shape=(), dtype=pieces[0]["dtype"])

        positions = [tuple(int(i) for i in piece["chunk_position"]) for piece in pieces]
        claims = collections.Counter(positions)

        # Per-axis chunk sizes, indexed by chunk position on that axis: uneven distributions make the size depend on
        # the position, never on a single global block shape. The position is read off the piece itself, so this one
        # pass builds the position -> block mapping directly.
        blockdims: list[dict[int, int]] = [{} for _ in range(ndim)]
        by_position: dict[tuple[int, ...], da.Array] = {}
        for index, piece in enumerate(pieces):
            pos = positions[index]
            block = da.from_delayed(piece["future"], shape=tuple(piece["shape"]), dtype=piece["dtype"])
            if block.ndim != ndim:
                raise ValueError(
                    f"Block at chunk position {pos} has {block.ndim} dimension(s) but the first block has {ndim}; "
                    "cannot tile blocks of different dimensionality."
                )
            if len(pos) != ndim:
                raise ValueError(
                    f"Chunk position {pos} has {len(pos)} coordinate(s) for a {ndim}-dimensional array; the grid "
                    "position must have one coordinate per data axis."
                )
            for axis, (position, size) in enumerate(zip(pos, block.shape)):
                size = int(size)
                known = blockdims[axis].get(position)
                if known is not None and known != size:
                    raise ValueError(
                        f"Conflicting block shapes at chunk position {pos} on axis {axis}: a block of size {size} "
                        f"collides with an earlier block of size {known}. One grid position must map to exactly one "
                        "chunk shape."
                    )
                blockdims[axis][position] = size
            if pos in by_position:
                # Distinct shapes at one position surface as the conflict above; identical ones would silently
                # overwrite each other and drop a chunk from the reconstructed array.
                raise ValueError(
                    f"{claims[pos]} pieces claim the same chunk position {pos} for a {ndim}-axis array "
                    f"(axes 0..{ndim - 1}): chunk positions are explicit and must be distinct; the gather metadata "
                    "is inconsistent."
                )
            by_position[pos] = block

        # The grid extent is whatever positions the pieces actually span -- not ``global_shape // block_shape``, which
        # is only correct for a uniform distribution.
        grid_extent = tuple(max(dims) + 1 for dims in blockdims)

        for axis, dims in enumerate(blockdims):
            sizes = []
            for position in range(grid_extent[axis]):
                if position not in dims:
                    raise ValueError(
                        f"Missing chunk at position {position} on axis {axis} (grid {grid_extent}); the blocks cover "
                        f"positions {sorted(dims)} only, so the reconstructed array would have a hole."
                    )
                sizes.append(dims[position])
            covered = sum(sizes)
            if covered != global_shape[axis]:
                raise ValueError(
                    f"Blocks cover {covered} element(s) on axis {axis} (blockdims {tuple(sizes)}) but "
                    f"global_shape[{axis}] is {global_shape[axis]} for global_shape {global_shape}."
                )

        def nest(extent: tuple[int, ...], prefix: tuple[int, ...] = ()) -> Any:
            """Nest the pieces by chunk position, mirroring the grid (row-major, the ``da.block`` convention)."""
            if not extent:
                return by_position[prefix]
            return [nest(extent[1:], (*prefix, i)) for i in range(extent[0])]

        # dask concatenates uneven blockdims natively; only the inference above ever assumed uniformity.
        return da.block(nest(grid_extent))

    @staticmethod
    def __in_client_loop(client):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        return loop is client.loop.asyncio_loop

    @staticmethod
    def run_task_sync(coro, loop):
        container = {}
        done = threading.Event()

        def callback():
            task = asyncio.create_task(coro)

            async def wrapper():
                try:
                    container["result"] = await task
                finally:
                    done.set()

            asyncio.create_task(wrapper())

        loop.call_soon_threadsafe(callback)
        done.wait()
        return container.get("result")

    @staticmethod
    def make_topic(arrays, when) -> str:
        return f"{when}|" + "|".join(sorted(arrays))


def _grid_extent_from_positions(positions: Collection[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
    """Per-data-axis chunk-grid extent observed in a set of chunk positions.

    The positions themselves enumerate the MPI chunk indices, so ``max(position) + 1`` per axis is the grid extent no
    matter how the chunks are sized: unlike ``global_shape // chunk_shape`` it stays correct when the chunk
    distribution is uneven (chunks of different sizes). ``None`` when no position was observed, i.e. when there is
    nothing to read the extent off.

    Repeats carry no layout meaning here: a precompute event holds one entry per (bridge, reduction), so a bridge's
    position legitimately appears once per reduction. Degenerate positions -- several pieces claiming ONE position --
    are rejected by the full-chunk tiler and by the precompute path, never repaired into a guessed grid.
    """
    coords = [tuple(int(v) for v in c) for c in positions]
    if not coords:
        return None
    ndim = len(coords[0])
    if any(len(c) != ndim for c in coords):
        raise ValueError(
            f"Chunk positions {sorted(set(coords))} do not all have the same number of coordinates; every position "
            "must carry one coordinate per data axis."
        )
    return tuple(max(c[axis] for c in coords) + 1 for axis in range(ndim))


def _payload_stats(futures_entries: Collection[Any]) -> Tuple[int, int]:
    """Number of distinct chunks and received bytes implied by a topic event's futures entries.

    Entries carry ``chunk_position``, ``shape`` and ``dtype`` on both delivery paths, so the chunk count is one per
    bridge (not one per reduction: the precompute path ships several entries per chunk) and the byte count is the
    size of what actually crossed the wire -- the full chunks, or the precomputed partials.

    - ``:param futures_entries:`` The event's futures entries.
    - ``:return:`` ``(chunks, bytes)``.
    """
    positions = set()
    nbytes = 0
    for entry in futures_entries:
        positions.add(tuple(entry.get("chunk_position") or ()))
        shape = entry.get("shape")
        dtype = entry.get("dtype")
        if shape and dtype is not None:
            nbytes += int(np.prod(shape)) * np.dtype(dtype).itemsize
    return len(positions), nbytes
