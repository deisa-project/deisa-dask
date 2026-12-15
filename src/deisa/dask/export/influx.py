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
"""Zero-dependency InfluxDB line-protocol exporter (the restricted-environment backend).

Influx line protocol (ILP) is a plain-text format: appending lines to a file costs nothing at run time and
needs no network access, which is what a supercomputer without internet access requires. The file is ingested
after the run::

    influx write --host http://localhost:8086 --org deisa --token "$INFLUX_TOKEN" \
        --bucket deisa --file /scratch/run17/deisa-metrics.inp

(``ingest-influx.sh`` in ``example/grafana/`` wraps the same command.) Grafana reads the bucket back through
its native InfluxDB datasource.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import List, Optional, TextIO

from deisa.dask.export.base import Exporter
from deisa.dask.export.store import Sample, SampleStore

logger = logging.getLogger(__name__)

DEFAULT_INFLUX_PATH = "deisa-metrics.inp"
DEFAULT_INFLUX_FLUSH_EVERY = 16

# Characters that must be backslash-escaped in an ILP tag key or tag value.
_ILP_TAG_ESCAPES = (("\\", "\\\\"), (",", "\\,"), ("=", "\\="), (" ", "\\ "))


def _escape_tag(text: str) -> str:
    """Escape an ILP tag key or tag value.

    - ``:param text:`` Raw tag text (an array or callback name, typically).
    """
    for raw, escaped in _ILP_TAG_ESCAPES:
        text = text.replace(raw, escaped)
    return text


def _escape_measurement(text: str) -> str:
    """Escape an ILP measurement.

    ``Deisa.export`` keys are validated to need no escaping; this keeps a directly written ``SampleStore`` entry
    ingestible too. Measurement rules differ from tags: only backslash, comma and space are special.

    - ``:param text:`` Raw measurement text (the export key).
    """
    for raw, escaped in (("\\", "\\\\"), (",", "\\,"), (" ", "\\ ")):
        text = text.replace(raw, escaped)
    return text


class Influx(Exporter):
    """Append metric samples as InfluxDB line-protocol lines to a file.

    Each sample becomes one line::

        <measurement>,timestep=<t>,callback=<cb>,array=<arr> value=<float> <timestamp_ns>

    ``measurement`` is the export key (validated by ``Deisa.export`` to be ILP-clean without escaping), and
    ``timestep`` is kept as a TAG, not as the timestamp: the timestamp is the wall-clock time of the record so
    that a post-run ingest keeps the real ordering, while the simulation clock stays queryable/groupable.

    Lines are buffered and written in batches of ``flush_every`` records, then flushed on :meth:`Exporter.stop`
    (also at ``Deisa`` teardown). Non-finite values (``nan``/``inf``) are skipped: the ILP float grammar has no
    spelling for them.

    Thread-safe: ``Deisa`` calls :meth:`Exporter.export` from the callback threads *and* from the event loop, so
    every mutation of the buffer, the file handle and :attr:`lines_written` happens under one lock. Each sample
    is therefore written exactly once, in whole lines.

    - ``:param path:`` File to append to (created if absent; its directory must exist — a missing directory
      raises at :meth:`Exporter.start`, i.e. fail-fast at configuration time).
    - ``:param flush_every:`` Number of buffered records that triggers a write; defaults to 16. Use 1 to write
      every record immediately (tests, debugging). It is also a *latency* knob: the buffer is flushed from
      whichever thread writes the record that fills it, so a small value trades throughput for fresher data in
      Grafana (a batch of 1 also flushes the built-in metrics on every event).
    """

    def __init__(self, path: str = DEFAULT_INFLUX_PATH, flush_every: int = DEFAULT_INFLUX_FLUSH_EVERY) -> None:
        super().__init__()
        if flush_every < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every!r}")
        self.path = os.fspath(path)
        self.flush_every = int(flush_every)
        self._lock = threading.Lock()
        self._file: Optional[TextIO] = None
        self._buffer: List[str] = []
        self.lines_written = 0

    def _start(self) -> None:
        # Fail fast (configuration time) if the target is not writable.
        self._file = open(self.path, "a", encoding="utf-8")
        logger.info(f"Influx: appending Influx line protocol to {os.path.abspath(self.path)}")

    def _stop(self) -> None:
        with self._lock:
            self._flush_locked()
            if self._file is not None:
                self._file.close()
                self._file = None

    def _export(self, samples: SampleStore) -> None:
        with self._lock:
            for sample in samples.drain():
                line = self.format_line(sample)
                if line is None:
                    continue
                self._buffer.append(line)
            if len(self._buffer) >= self.flush_every:
                self._flush_locked()

    def _flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        """Write and clear the buffer; the caller holds :attr:`_lock`."""
        if not self._buffer or self._file is None:
            return
        self._file.write("\n".join(self._buffer) + "\n")
        self._file.flush()
        self.lines_written += len(self._buffer)
        self._buffer.clear()

    @staticmethod
    def format_line(sample: Sample) -> Optional[str]:
        """Render one sample as an ILP line, or ``None`` when the value cannot be represented.

        - ``:param sample:`` The sample to render.
        - ``:return:`` One ILP line (no trailing newline), or ``None`` for a non-finite value.
        """
        if not math.isfinite(sample.value):
            logger.debug(
                f"Influx: skipping non-finite value for key={sample.key!r} timestep={sample.timestep} "
                f"(value={sample.value!r} has no Influx line-protocol spelling)"
            )
            return None
        parts = [f"timestep={sample.timestep}"]
        parts.extend(f"{_escape_tag(str(tag))}={_escape_tag(str(value))}" for tag, value in sorted(sample.tags.items()))
        tags = "," + ",".join(parts)
        timestamp_ns = int(round(sample.timestamp * 1e9))
        return f"{_escape_measurement(sample.key)}{tags} value={sample.value!r} {timestamp_ns}"

    def __repr__(self) -> str:
        return (
            f"Influx(path={self.path!r}, flush_every={self.flush_every}, "
            f"lines_written={self.lines_written}, started={self._started})"
        )
