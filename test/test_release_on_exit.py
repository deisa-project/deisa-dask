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
"""``execute_callbacks()`` is the analysis' terminal hook: it releases every key it still desires.

After the call returns nothing can read a delivered key any more (registration is sealed on entry and
the call returns only once the bridges are done and the callback tasks have drained), so leaving the
last window's keys desired would pin them on the scheduler until the process dies. An ordered shutdown
(the worker is retired after the analysis returns) then reports the cluster as having lost scattered
data that nobody needed any more.

These tests drive a real ``LocalCluster`` with FakeComm bridges (the deterministic harness the rest of
the suite uses) and read the scheduler's own client-state, which is the single source of truth for
"who still wants what".
"""

import os

import pytest
from deisa.core import Window
from distributed import Client, LocalCluster
from TestSimulator import TestSimulation
from utils import async_close_bridges, wait_for

from deisa.dask import Deisa
from deisa.dask.constants import CLIENT_KEY

WINDOW = 3
STEPS = 4
GRID = 32
MPI = (2, 2)
# One frame of precompute partials, per bridge and per reduction: the last frames that stay in the
# window are the keys this hook must release.
PARTIAL_PREFIX = "deisapressure-partial-pressure-"


def _desired(client: Client):
    """``{client_key: [desired key, ...]}`` for the real client and the publish pseudo-client."""

    def _snapshot(real_client_id, dask_scheduler=None):
        wanted = {}
        for client_key in (real_client_id, CLIENT_KEY):
            client_state = dask_scheduler.clients.get(client_key)
            wanted[client_key] = sorted(task.key for task in client_state.wants_what) if client_state else []
        return wanted

    return client.run_on_scheduler(_snapshot, client.id)


def _resident_pure_data(client: Client):
    """Keys still held on workers as plain data (scattered futures) -- what a dying worker would lose."""

    def _snapshot(dask_scheduler=None):
        return sorted(
            key for key, task in dask_scheduler.tasks.items() if task.state == "memory" and task.run_spec is None
        )

    return client.run_on_scheduler(_snapshot)


@pytest.fixture
def analysis_env():
    """A LocalCluster + the scheduler address the analysis discovers, plus the shared call log."""
    cluster = LocalCluster(
        n_workers=1,
        threads_per_worker=2,
        processes=True,
        dashboard_address=":0",
        worker_dashboard_address=":0",
    )
    cluster.wait_for_workers(1, timeout=60)
    os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = cluster.scheduler_address
    client = Client(cluster, name="release-on-exit")
    try:
        yield client, cluster
    finally:
        client.close()
        cluster.close()


def _run_windowed_analysis(client: Client, steps: int = STEPS, window: int = WINDOW):
    """Run one precompute (sum/max) analysis over ``steps`` frames, ending naturally via bridge.close.

    Returns the live Deisa instance and the number of callback invocations: the Deisa object is
    deliberately not dropped, because the sliding window it holds is exactly what keeps the final
    frames' partials desired until ``execute_callbacks`` releases them.
    """
    sim = TestSimulation(
        client,
        mpi_parallelism=MPI,
        arrays_metadata={"pressure": {"global_shape": (GRID, GRID), "chunk_shape": (GRID // 2, GRID // 2)}},
        wait_for_go=False,
    )
    deisa = Deisa(wait_for_go=False)
    calls = []

    @deisa.register(Window("pressure", window))
    def cb(pressure):
        calls.append(
            (
                pressure[-1].timestep,
                float(pressure[-1].sum().compute()),
                float(pressure[-1].max().compute()),
            )
        )

    for ts in range(1, steps + 1):
        sim.generate_data("pressure", iteration=ts)
        assert wait_for(lambda: len(calls) == ts, timeout=120), f"only {len(calls)} callback(s) fired"
    async_close_bridges(sim.bridges, steps)
    return deisa, len(calls)


@pytest.mark.timeout(180)
@pytest.mark.xdist_group(name="serial")
def test_execute_callbacks_releases_every_desired_key(analysis_env):
    """After the call returns, neither client identity desires anything and no scattered data is left.

    The window keeps its last frames after the final callback (an eviction only happens on the next
    append, and none follows), so their precompute partials are still desired when the analysis ends.
    That is the state this hook has to clear: replaying the pre-fix event order would leave them on the
    scheduler, and the worker retirement that follows reports them as unrecoverably lost.
    """
    client, _ = analysis_env
    deisa, nb_calls = _run_windowed_analysis(client)
    assert nb_calls == STEPS

    # The window really does still hold frames: this is the retention the hook exists for.
    assert any(len(state["window"]) > 0 for cb in deisa._callbacks.values() for state in cb["state"].values())

    deisa.execute_callbacks()

    wanted = _desired(deisa.client)
    assert wanted[deisa.client.id] == [], f"the analysis client still desires: {wanted[deisa.client.id]}"
    assert wanted[CLIENT_KEY] == [], f"the pseudo-client still desires: {wanted[CLIENT_KEY]}"
    assert _resident_pure_data(client) == [], "scattered data is still resident on the workers"


@pytest.mark.timeout(180)
@pytest.mark.xdist_group(name="serial")
def test_skipping_the_release_reproduces_the_retention(analysis_env, monkeypatch):
    """Revert-mutation proof: without the release step the final window's partials stay desired.

    The mutation is the pre-fix tree's exact behaviour (``execute_callbacks`` returns without releasing),
    and the assertion is on the keys the pre-fix shutdown then loses.
    """
    client, _ = analysis_env
    monkeypatch.setattr(Deisa, "_release_all_desired_keys", lambda self: None)

    deisa, nb_calls = _run_windowed_analysis(client)
    assert nb_calls == STEPS
    deisa.execute_callbacks()

    wanted = _desired(deisa.client)
    still_desired = [key for key in wanted[deisa.client.id] if key.startswith(PARTIAL_PREFIX)]
    assert still_desired, (
        f"expected the final window's precompute partials to stay desired, got {wanted[deisa.client.id]}"
    )
    # ... and they are exactly the plain scattered data a dying worker would be reported to lose.
    assert sorted(_resident_pure_data(client)) == sorted(still_desired)


@pytest.mark.timeout(180)
@pytest.mark.xdist_group(name="serial")
def test_release_covers_the_publish_pseudo_client(analysis_env):
    """The ``CLIENT_KEY`` identity is released too, not just the real client.

    The bridges publish every frame under ``CLIENT_KEY`` before the topic handler claims it, and the
    hook releases whatever is left there defensively. A residual desire is registered by hand here: by
    the end of a healthy run that set is empty, so this is the only deterministic way to exercise the
    pseudo-client branch.
    """
    client, _ = analysis_env
    deisa, _ = _run_windowed_analysis(client)
    deisa.execute_callbacks()

    # ``execute_callbacks`` leaves one key behind for the analysis to publish a desire for: the actor.
    actor_key = next(key for key in client.run_on_scheduler(lambda dask_scheduler=None: sorted(dask_scheduler.tasks)))
    client._send_to_scheduler({"op": "client-desires-keys", "keys": [actor_key], "client": CLIENT_KEY})
    assert wait_for(lambda: actor_key in _desired(deisa.client)[CLIENT_KEY], timeout=10), (
        "pseudo-client desire not registered"
    )

    deisa._release_all_desired_keys()

    assert wait_for(lambda: actor_key not in _desired(deisa.client)[CLIENT_KEY], timeout=10), (
        f"pseudo-client still desires {actor_key}"
    )
