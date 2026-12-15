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
"""Metric export backends for the Deisa client.

Metrics recorded in the Deisa client process (user callbacks via ``Deisa.export``, plus the built-in
simulation-flow metrics) are written to a :class:`~deisa.dask.export.store.SampleStore` and drained by exactly
one :class:`~deisa.dask.export.base.Exporter`:

- :class:`~deisa.dask.export.prometheus.Prometheus` — pull: a ``/metrics`` endpoint in the client process,
  scraped by Prometheus (needs the optional ``prometheus_client`` dependency).
- :class:`~deisa.dask.export.influx.Influx` — push to a file: InfluxDB line-protocol lines appended to a path,
  ingested after the run (zero dependencies; the restricted-supercomputer answer).

Export is configured by passing an already-built backend instance to the one ``export=`` keyword argument::

    deisa = Deisa()  # export off (default, fully inert)
    deisa = Deisa(export=Prometheus())  # host 0.0.0.0, OS-chosen port
    deisa = Deisa(export=Prometheus(host="0.0.0.0", port=9100))
    deisa = Deisa(export=Influx())  # default path and flush_every
    deisa = Deisa(export=Influx(path="/scratch/run17/deisa.inp", flush_every=64))

Every backend option lives on the backend constructor, so a misspelled one is a ``TypeError`` there — and
``Deisa`` rejects anything that is not an :class:`Exporter` instance with a corrective example.
"""

from __future__ import annotations

from deisa.dask.export.base import Exporter
from deisa.dask.export.influx import Influx
from deisa.dask.export.prometheus import Prometheus
from deisa.dask.export.store import Sample, SampleStore

__all__ = [
    "Exporter",
    "Influx",
    "Prometheus",
    "Sample",
    "SampleStore",
]
