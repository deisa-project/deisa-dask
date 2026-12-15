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
"""The :class:`Exporter` backend contract."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from deisa.dask.export.store import SampleStore

logger = logging.getLogger(__name__)


class Exporter(ABC):
    """Base class of the metric export backends.

    An exporter owns a backend (an HTTP endpoint, a file, ...) and is driven by the Deisa client:

    - :meth:`start` is called once, when the ``Deisa`` client is constructed. It MAY raise: a misconfigured
      backend (bad port, unwritable path, missing optional dependency) must fail fast at configuration time
      rather than at the end of a long simulation.
    - :meth:`stop` is called when the ``Deisa`` client is torn down and :meth:`export` when samples have been
      recorded. NEITHER may raise: a backend failure is logged and the analysis run continues (a metrics
      backend must never kill the in-situ analysis).

    The error policy is enforced here, once, by the concrete template methods: subclasses implement
    :meth:`_start`, :meth:`_stop` and :meth:`_export` and inherit the fail-fast / log-and-degrade behavior
    instead of repeating it. This is why the policy cannot be silently broken by a new backend.

    Two backend styles are supported by the same contract:

    - pull (Prometheus): :meth:`_export` is a no-op, the backend re-renders the latest value of every sample at
      scrape time from the passed :class:`~deisa.dask.export.store.SampleStore`.
    - push (Influx): :meth:`_export` drains the store and appends the new records to its sink.
    """

    def __init__(self) -> None:
        self._started = False

    @property
    def started(self) -> bool:
        """Whether :meth:`start` succeeded and :meth:`stop` has not run yet."""
        return self._started

    def start(self) -> None:
        """Start the backend.

        May raise: this is the configuration-time fail-fast point (decision #5 of the export design).

        Idempotent: starting an already started exporter is a no-op.
        """
        if self._started:
            return
        self._start()
        self._started = True

    def stop(self) -> None:
        """Stop the backend and flush whatever it buffered.

        Never raises: a teardown failure is logged and swallowed (log-and-degrade). Idempotent.
        """
        if not self._started:
            return
        # Clear the flag first: a failing `_stop` must not be retried forever (e.g. from a later `__del__`).
        self._started = False
        try:
            self._stop()
        except Exception as e:
            logger.error(f"{type(self).__name__}.stop() failed, continuing: {e}", exc_info=True)

    def export(self, samples: SampleStore) -> None:
        """Drain/refresh ``samples`` into the backend.

        Never raises: a backend write failure is logged and swallowed (log-and-degrade). A no-op before
        :meth:`start` or after :meth:`stop`, so a late sample can never resurrect a closed backend.

        May be called concurrently from several threads: ``Deisa`` writes samples from its callback threads
        (which run in ``asyncio.to_thread``) *and* from the event-loop thread, so a backend that keeps mutable
        state must synchronize it. The :class:`~deisa.dask.export.store.SampleStore` and the two bundled
        backends do.

        - ``:param samples:`` The client's :class:`~deisa.dask.export.store.SampleStore`.
        """
        if not self._started:
            return
        try:
            self._export(samples)
        except Exception as e:
            logger.error(f"{type(self).__name__}.export() failed, dropping this batch: {e}", exc_info=True)

    @abstractmethod
    def _start(self) -> None:
        """Backend-specific start: may raise (fail-fast)."""

    @abstractmethod
    def _stop(self) -> None:
        """Backend-specific stop: must flush its buffers."""

    @abstractmethod
    def _export(self, samples: SampleStore) -> None:
        """Backend-specific export of ``samples``."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(started={self._started})"
