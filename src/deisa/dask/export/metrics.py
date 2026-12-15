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
"""The export API contract: built-in metric names, ambient callback context, key/value validation.

Kept out of ``deisa.py`` so the same rules can be unit-tested (and reused) without a Deisa instance.
"""

from __future__ import annotations

import numbers
import re
from contextvars import ContextVar
from typing import Any, Optional, Tuple

import numpy as np

# Built-in client-side metrics, written by Deisa itself into the same store as the user metrics. Cardinality
# rule: label by array/callback, never by cell or task id.
METRIC_TIMESTEP = "deisa_timestep"
METRIC_TIMESTEP_LAG = "deisa_timestep_lag_seconds"
METRIC_CHUNKS_RECEIVED = "deisa_chunks_received_total"
METRIC_BYTES_RECEIVED = "deisa_chunks_received_bytes_total"
METRIC_CALLBACK_DURATION = "deisa_callback_duration_seconds"
METRIC_CALLBACK_EXCEPTIONS = "deisa_callback_exceptions_total"

# How many not-yet-consumed timestep arrivals Deisa remembers for ``deisa_timestep_lag_seconds``. Arrivals are
# keyed by ``(array, timestep)`` and consumed one by one, so a pipelined event cannot overwrite the arrival of the
# event still being processed; the bound only matters for timesteps that no callback ever consumes (e.g. a
# window that never fills).
MAX_TRACKED_TIMESTEP_ARRIVALS = 256

# Prometheus-safe metric name and ILP-clean measurement: no escaping needed downstream.
KEY_PATTERN = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")

# (callback name, array name) of the callback currently running on this thread. Set by ``Deisa`` around the user
# callbacks so ``Deisa.export`` can tag every user sample with its context for free; a ``ContextVar`` keeps it
# correct across the ``asyncio.to_thread`` hop and across concurrent callbacks.
EXPORT_CONTEXT: ContextVar[Tuple[Optional[str], Optional[str]]] = ContextVar(
    "deisa_export_context", default=(None, None)
)


def current_export_context() -> Tuple[Optional[str], Optional[str]]:
    """Return ``(callback_name, array_name)`` of the running callback, or ``(None, None)`` outside a callback."""
    return EXPORT_CONTEXT.get()


def validate_key(key: Any) -> str:
    """Validate an export key and return it unchanged.

    - ``:param key:`` Candidate metric name.
    - ``:raises ValueError:`` ``key`` is not a ``str`` matching ``[a-zA-Z_][a-zA-Z0-9_]*``.
    """
    if not isinstance(key, str) or KEY_PATTERN.match(key) is None:
        raise ValueError(
            f"invalid export key {key!r}: metric keys must match [a-zA-Z_][a-zA-Z0-9_]* "
            f"(a Prometheus metric name that is also an Influx measurement, no escaping needed), "
            f"e.g. 'temperature_sum' or 'callback_2_mean'"
        )
    return key


def coerce_value(value: Any) -> float:
    """Coerce an export value to ``float``.

    Accepted: ``int``, ``float``, ``bool`` and the numpy float/integer/bool scalars (anything that is a real
    scalar). Anything else — arrays, lists, strings, complex numbers, objects — is a user bug and fails fast at
    the call site.

    - ``:param value:`` Candidate metric value.
    - ``:raises TypeError:`` ``value`` is not a real scalar.
    """
    # ``numbers.Real`` covers int/float/bool and the numpy float/integer scalars, and excludes complex (which
    # ``float()`` would silently truncate to its real part), strings (which ``float()`` would parse) and ndarrays.
    if isinstance(value, (numbers.Real, np.bool_)) and not isinstance(value, np.ndarray):
        return float(value)
    raise TypeError(
        f"invalid export value of type {type(value).__name__}: metric values must be a real scalar "
        f"(int, float, bool or a numpy scalar — not complex, str or array); reduce arrays first, e.g. "
        f"deisa.export('temperature_sum', arr.sum().compute(), timestep=t)"
    )


def coerce_timestep(timestep: Any) -> int:
    """Validate the required keyword-only timestep and return it as ``int``.

    - ``:param timestep:`` Simulation timestep the value belongs to.
    - ``:raises TypeError:`` ``timestep`` is not an integer.
    """
    if isinstance(timestep, bool) or not isinstance(timestep, (int, np.integer)):
        raise TypeError(
            f"invalid export timestep {timestep!r}: timestep is required and must be an int "
            f"(the simulation timestep the value belongs to, e.g. timestep=arr.timestep)"
        )
    return int(timestep)
