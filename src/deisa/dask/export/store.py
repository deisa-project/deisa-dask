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
"""Thread-safe sample store shared by every export backend."""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

# Retention: the store keeps the newest ``DEFAULT_MAX_TIMESTEPS`` timesteps (in first-write order) and drops the
# older ones. A pull backend renders the latest value of each series, so historical timesteps are dead weight for
# it; a push backend only needs them to de-duplicate a re-written ``(key, timestep)``.
DEFAULT_MAX_TIMESTEPS = 1024

# Series identity used by pull backends: a metric name plus its full tag set (there is one observable gauge per
# series, whatever the timestep).
SeriesKey = Tuple[str, Tuple[Tuple[str, str], ...]]


def series_key(sample: "Sample") -> SeriesKey:
    """Return the series identity of ``sample``: its key plus its tag set, order-insensitive.

    - ``:param sample:`` The sample to identify.
    """
    return (sample.key, tuple(sorted((str(name), str(value)) for name, value in sample.tags.items())))


@dataclass(frozen=True)
class Sample:
    """One recorded metric sample.

    - ``:param key:`` Metric name, e.g. ``"temperature_sum"``. Keys are validated by ``Deisa.export`` to
      ``[a-zA-Z_][a-zA-Z0-9_]*`` so they are legal as a Prometheus metric name and as an Influx measurement.
    - ``:param value:`` Numeric value. Always a ``float``: the recorder coerces int/float/bool/numpy scalars.
    - ``:param timestep:`` Simulation timestep the value belongs to (explicit, never inferred).
    - ``:param timestamp:`` Wall-clock time (``time.time()``) at which the value was recorded.
    - ``:param tags:`` Label set attached by the recorder (``callback`` and/or ``array``); never user data.
    """

    key: str
    value: float
    timestep: int
    timestamp: float
    tags: Mapping[str, str] = field(default_factory=dict)


class SampleStore:
    """Thread-safe store of metric samples, keyed by ``(key, timestep)``.

    This is the single write target of the export path: ``Deisa.export`` and the built-in metrics only write
    here, exporters drain it (see :class:`~deisa.dask.export.base.Exporter`). The store keeps the latest value
    per ``(key, timestep)`` pair (a duplicate is last-write-wins, logged at debug level) plus a wall-clock
    timestamp per record, a change-ordered view of the records written since the last drain, which is what
    push-style backends (Influx) append, and a latest-per-series view, which is what pull-style backends
    (Prometheus) render.

    Retention: only the ``max_timesteps`` newest timesteps (in first-write order) are kept in the
    ``(key, timestep)`` history; older timesteps are dropped as new ones arrive, so a long run's memory is
    bounded by ``max_timesteps`` x the number of series. The latest-per-series view is never pruned: it is
    bounded by the number of series, not by the run length.

    - ``:param max_timesteps:`` Number of timesteps to retain in the history; ``None`` keeps everything (tests,
      forensic runs).
    """

    def __init__(self, *, max_timesteps: Optional[int] = DEFAULT_MAX_TIMESTEPS) -> None:
        if max_timesteps is not None and max_timesteps < 1:
            raise ValueError(f"max_timesteps must be >= 1 or None, got {max_timesteps!r}")
        self.max_timesteps = max_timesteps
        self._lock = threading.Lock()
        self._samples: Dict[Tuple[str, int], Sample] = {}
        # Change-ordered pending records: a re-write of an existing (key, timestep) moves to the end.
        self._pending: "collections.OrderedDict[Tuple[str, int], Sample]" = collections.OrderedDict()
        # Newest sample per series (key + tag set): one render step, whatever the run length.
        self._latest: Dict[SeriesKey, Sample] = {}
        # Retention bookkeeping: timesteps in first-write order and the slots that belong to each one.
        self._timesteps: "collections.OrderedDict[int, None]" = collections.OrderedDict()
        self._slots_by_timestep: Dict[int, List[Tuple[str, int]]] = {}
        self.duplicate_count = 0

    def write(
        self,
        key: str,
        value: float,
        *,
        timestep: int,
        tags: Optional[Mapping[str, str]] = None,
        timestamp: Optional[float] = None,
    ) -> Sample:
        """Record one sample, replacing any previous sample for the same ``(key, timestep)``.

        A duplicate is last-write-wins at the sink too: the rewritten record keeps the *original* record
        timestamp (unless ``timestamp`` is given explicitly), so a push backend re-emitting it overwrites the
        same InfluxDB point instead of adding a second one.

        - ``:param key:`` Metric name.
        - ``:param value:`` Numeric value; stored as ``float``.
        - ``:param timestep:`` Simulation timestep the value belongs to (keyword-only).
        - ``:param tags:`` Optional label set (``callback``, ``array``).
        - ``:param timestamp:`` Wall-clock time to stamp; defaults to ``time.time()`` (injectable for tests).
        - ``:return:`` The stored :class:`Sample`.
        """
        explicit_timestamp = timestamp is not None
        sample = Sample(
            key=key,
            value=float(value),
            timestep=int(timestep),
            timestamp=time.time() if timestamp is None else float(timestamp),
            tags=dict(tags or {}),
        )
        slot = (sample.key, sample.timestep)
        with self._lock:
            previous = self._samples.get(slot)
            if previous is not None:
                self.duplicate_count += 1
                logger.debug(
                    f"SampleStore.write: duplicate sample key={sample.key!r} timestep={sample.timestep} "
                    f"— last write wins (previous value={previous.value!r})"
                )
                if not explicit_timestamp:
                    sample = replace(sample, timestamp=previous.timestamp)
                # Re-insert so the pending view stays change-ordered.
                self._pending.pop(slot, None)
            else:
                self._timesteps[sample.timestep] = None
                self._slots_by_timestep.setdefault(sample.timestep, []).append(slot)
                self._prune_locked()
            self._samples[slot] = sample
            self._pending[slot] = sample
            self._latest[series_key(sample)] = sample
        return sample

    def _prune_locked(self) -> None:
        """Drop the oldest timesteps until at most ``max_timesteps`` are retained (lock held)."""
        while self.max_timesteps is not None and len(self._timesteps) > self.max_timesteps:
            dropped, _ = self._timesteps.popitem(last=False)
            for slot in self._slots_by_timestep.pop(dropped, ()):
                self._samples.pop(slot, None)

    def drain(self, limit: Optional[int] = None) -> List[Sample]:
        """Remove and return the samples written since the previous drain, oldest change first.

        - ``:param limit:`` Maximum number of records to remove; ``None`` drains everything pending.
        """
        drained: List[Sample] = []
        with self._lock:
            while self._pending and (limit is None or len(drained) < limit):
                _, sample = self._pending.popitem(last=False)
                drained.append(sample)
        return drained

    def snapshot(self) -> List[Sample]:
        """Return a copy of the retained ``(key, timestep)`` history, ordered by ``(key, timestep)``.

        Diagnostic/forensic view: it costs one entry per retained timestep, so pull backends must render
        :meth:`latest` instead.
        """
        with self._lock:
            return [self._samples[slot] for slot in sorted(self._samples)]

    def latest(self) -> List[Sample]:
        """Return the newest stored sample of every series (metric key + tag set).

        What pull-style backends render: one entry per observable gauge, independent of how many timesteps have
        been written, so a scrape costs the same after 10 steps and after 10 000.
        """
        with self._lock:
            return list(self._latest.values())

    def get(self, key: str, timestep: int) -> Optional[Sample]:
        """Return the stored sample for ``(key, timestep)``, or ``None``.

        - ``:param key:`` Metric name.
        - ``:param timestep:`` Simulation timestep.
        """
        with self._lock:
            return self._samples.get((key, timestep))

    def pending(self) -> int:
        """Number of samples written since the last drain."""
        with self._lock:
            return len(self._pending)

    def clear(self) -> None:
        """Drop every stored and pending sample (the duplicate counter is kept)."""
        with self._lock:
            self._samples.clear()
            self._pending.clear()
            self._latest.clear()
            self._timesteps.clear()
            self._slots_by_timestep.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    def __repr__(self) -> str:
        return (
            f"SampleStore(samples={len(self)}, pending={self.pending()}, series={len(self._latest)}, "
            f"duplicates={self.duplicate_count}, max_timesteps={self.max_timesteps})"
        )
