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
"""Tests for the Grafana example's end-of-run detector.

``example/grafana/analysis.py`` is not part of the package (examples are not importable as ``deisa.*``), so the
module is loaded from its path with ``importlib``. Only ``StabilityMonitor`` is exercised -- the Deisa callbacks
around it are verified by the example's manual end-to-end runs -- which needs no MPI, no Dask cluster and no
export backend.

The series are synthetic but shaped like the example's real window means: a long rise whose per-step relative
change shrinks monotonically, then a peak turnaround and a much smaller tail.
"""

import importlib.util
import pathlib

import pytest

ANALYSIS_PATH = pathlib.Path(__file__).resolve().parents[1] / "example" / "grafana" / "analysis.py"


def _load_analysis():
    """Load ``example/grafana/analysis.py`` by path, under a private module name.

    - ``:return:`` The imported example module.
    """
    spec = importlib.util.spec_from_file_location("grafana_example_analysis", ANALYSIS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def analysis():
    return _load_analysis()


def _series(start, relative_steps):
    """Build a value series from the relative step changes the detector will measure.

    - ``:param start:`` First value of the series.
    - ``:param relative_steps:`` Per-step relative changes; ``relative_steps[i]`` separates ``values[i]`` and
      ``values[i + 1]``, so a series of ``n`` values has ``n - 1`` comparisons.
    - ``:return:`` The list of values.
    """
    values = [start]
    for relative_step in relative_steps:
        values.append(values[-1] * (1.0 + relative_step))
    return values


def _run(analysis, values, start_timestep=2, **monitor_kwargs):
    """Feed ``values`` to a fresh monitor and return the index of the value that tripped it (``None`` if none).

    - ``:param analysis:`` The loaded example module.
    - ``:param values:`` Full-window means, oldest first.
    - ``:param start_timestep:`` Timestep of ``values[0]``; consecutive values get consecutive timesteps, as in the
      example (a full window first exists at ``WINDOW - 1 == 2``).
    - ``:param monitor_kwargs:`` ``fraction`` / ``patience`` overrides for ``StabilityMonitor``.
    - ``:return:`` Index into ``values`` of the mean whose update reported the stop, or ``None``.
    """
    monitor = analysis.StabilityMonitor(**monitor_kwargs)
    for index, value in enumerate(values):
        _, should_stop = monitor.update(value, timestep=start_timestep + index)
        if should_stop:
            return index
    return None


def test_defaults_are_the_documented_ones(analysis):
    """The module defaults are the self-scaling 10%-of-the-initial-rate rule with two steps of patience."""
    assert analysis.STOP_FRACTION == 0.1
    assert analysis.STOP_PATIENCE == 2
    monitor = analysis.StabilityMonitor()
    assert monitor.fraction == analysis.STOP_FRACTION
    assert monitor.patience == analysis.STOP_PATIENCE


def test_first_mean_only_seeds_the_comparison(analysis):
    """A single mean has nothing to compare with, and one comparison is not yet a maximum."""
    monitor = analysis.StabilityMonitor(patience=1)
    assert monitor.update(8.0) == (None, False)
    # One comparison, an arbitrarily small change: the patience counter does not start before a maximum exists.
    relative_change, should_stop = monitor.update(8.0 * (1.0 + 1e-12))
    assert relative_change == pytest.approx(1e-12)
    assert should_stop is False
    assert monitor.stable_steps == 0


def test_fires_on_the_turnaround_of_the_60_step_envelope(analysis):
    """The 60-step shape (deltas 1.74% -> 0.31% -> 0.01%): stable at the plateau, never during the rise."""
    # Rise: 30 comparisons decaying from 1.74%/step to 0.31%/step. 10% of 1.74% is 0.174%, so none of them can
    # count as stable -- the detector must not fire while the field is still moving.
    rise = [0.0174 * (0.0031 / 0.0174) ** (index / 29) for index in range(30)]
    # Approach to the peak: the step change collapses (0.31% -> 0.01%), the turnaround the detector should catch.
    approach = [0.0031, 0.0020, 0.0010, 0.0004, 0.0001]
    # Plateau: the field has stopped moving.
    plateau = [1e-5] * 6
    values = _series(8.0, rise + approach + plateau)

    fired_at = _run(analysis, values)

    assert fired_at is not None
    # Not during the rise: every rise comparison is index 1..30 of the series (index 0 is the seed).
    assert fired_at > len(rise) + 1
    # And promptly on the collapse, not at the end of the plateau.
    assert fired_at <= len(rise) + len(approach) + 1


def test_long_envelope_does_not_fire_early(analysis):
    """Ben's 1000-step case: ~0.115%/step from the start, turnaround only after several hundred steps."""
    # Early slope of the long envelope: about 0.116%/step and monotonically shrinking, so no step early on can be
    # 10% of the maximum (10% of 0.1158% is 0.0116%).
    early = [0.001158 * (0.001140 / 0.001158) ** (index / 659) for index in range(660)]
    # Turnaround of *this* envelope: the step change collapses.
    turnaround = [0.0008, 0.0004, 0.00015, 0.00004, 0.00001]
    plateau = [1e-6] * 10
    values = _series(8.0, early + turnaround + plateau)

    fired_at = _run(analysis, values)

    assert fired_at is not None
    # The regression this detector replaces: every early step of the long envelope is already below the absolute
    # 2e-3 delta calibrated for the 60-step envelope, which fired at t=4 on a 1000-step run.
    assert max(early) < 2e-3
    # The relative rule rides the tiny initial slope instead of tripping on it.
    assert fired_at > 600
    # ... and still fires at this envelope's own turnaround, not at the plateau tail.
    assert fired_at <= len(early) + len(turnaround) + 1


def test_patience_requires_consecutive_stable_steps(analysis):
    """One sub-threshold step followed by a spike resets the counter; the stop comes on the second stable pair."""
    # Comparison 1 establishes the maximum (1.74%). Comparison 2 is stable (0.01% < 0.174%) but a single step is not
    # enough for patience=2; comparison 3 is a spike above the initial rate, which raises the maximum to 2% and
    # resets the counter.
    values = _series(8.0, [0.0174, 0.0001, 0.0200, 0.0001, 0.0001])

    monitor = analysis.StabilityMonitor(patience=2)
    fired = []
    for index, value in enumerate(values):
        relative_change, should_stop = monitor.update(value)
        if should_stop:
            fired.append((index, relative_change, monitor.stable_steps))

    # Fired exactly once, on the last value, after the two stable steps that survived the spike.
    assert len(fired) == 1
    index, relative_change, stable_steps = fired[0]
    assert index == 5
    assert relative_change == pytest.approx(1e-4)
    assert monitor.max_relative_change == pytest.approx(0.0200)
    assert stable_steps == 2


def test_gap_and_stale_samples_do_not_compare_across_steps(analysis):
    """A skipped or out-of-order timestep never measures a change across two steps.

    The callback runs on Dask's thread pool, so an invocation can finish after the next one started. Comparing the
    means of two non-adjacent timesteps would inflate the maximum (and so shift the threshold): ~0.23% instead of
    ~0.116% on the long envelope, which is what made a real 1000-step run fire at t=658 instead of t≈698.
    """
    start = 8.0
    monitor = analysis.StabilityMonitor()
    assert monitor.update(start, timestep=2) == (None, False)
    first = start * 1.0174
    assert monitor.update(first, timestep=3)[0] == pytest.approx(0.0174)

    # Timestep 4 has not been measured yet: the next mean belongs to t=5, so the comparison is re-seeded.
    five = first * 1.02
    assert monitor.update(five, timestep=5) == (None, False)
    assert monitor.comparisons == 1
    # A stale t=4 arriving afterwards is dropped: the baseline stays at t=5.
    assert monitor.update(first * 1.01, timestep=4) == (None, False)
    assert monitor.comparisons == 1

    # t=5 -> t=6 is one step, not two: the two-step change (~2.03%) must never be the recorded one.
    relative_change, should_stop = monitor.update(five * 1.01, timestep=6)
    assert relative_change == pytest.approx(0.01)
    assert should_stop is False
    assert monitor.max_relative_change == pytest.approx(0.0174)

    # Patience is a run of *consecutive* measured steps, so a gap ends the streak too -- a stable step before the
    # gap must not count towards a fire after it.
    monitor = analysis.StabilityMonitor()
    values = _series(start, [0.0174, 1e-4, 1e-4, 1e-4, 1e-4])
    # t=5 never arrives: the next mean is t=6.
    timesteps = (2, 3, 4, 6, 7, 8)
    assert monitor.update(values[0], timestep=timesteps[0]) == (None, False)
    # Comparison 1 establishes the maximum (1.74%).
    assert monitor.update(values[1], timestep=timesteps[1])[0] == pytest.approx(0.0174)
    # Comparison 2 is stable: one step of patience.
    assert monitor.update(values[2], timestep=timesteps[2]) == (pytest.approx(1e-4), False)
    assert monitor.stable_steps == 1

    # The gap re-seeds the baseline and resets the counter: the pre-gap stable step does not survive.
    assert monitor.update(values[3], timestep=timesteps[3]) == (None, False)
    assert monitor.stable_steps == 0

    # One post-gap stable step is not two: without the reset this call would complete the patience count.
    assert monitor.update(values[4], timestep=timesteps[4]) == (pytest.approx(1e-4), False)
    assert monitor.stable_steps == 1
    assert monitor.fired is False

    # The second post-gap stable step is what fires.
    fired_change, should_stop = monitor.update(values[5], timestep=timesteps[5])
    assert fired_change == pytest.approx(1e-4)
    assert should_stop is True
    assert monitor.stable_steps == 2
    # The fire-time log line reads this snapshot, taken under the lock: the live attributes may move on when a
    # callback thread calls update() again.
    assert monitor.fire_snapshot == (fired_change, monitor.max_relative_change, 2)


def test_large_patience_disables_the_early_exit(analysis):
    """``--stop-patience 999`` is the documented way to run to the loop bound: the detector never fires."""
    rise = [0.0174 * (0.0031 / 0.0174) ** (index / 29) for index in range(30)]
    plateau = [1e-6] * 40
    values = _series(8.0, rise + plateau)

    assert _run(analysis, values, patience=999) is None
