---
title: Memory and Data Lifecycle
weight: 3
tags:
  - Docs
  - Internals
  - Memory
prev: /docs/metrics
---

This page describes how long simulation data stays in memory on the Dask
cluster, who holds it, and when it is released. It exists because "data stays
in *memory* in the tasks-by-state view" is the expected steady state of a running
Deisa analysis — not a leak — and because the only known way to get *unbounded*
growth is to break one specific invariant (see [Diagnosing growth](#diagnosing-growth)).

## Short version

* Delivered data is pinned until the callback that received it has finished
  **and** the sliding window that holds it has rotated that frame out.
* `@deisa.register("arr")` uses a window of size 1: nothing survives the
  callback. Between two timesteps, the scheduler holds **no** `deisa` data keys
  (only the handshake actor).
* `@deisa.register(Window("arr", N))` with `N > 1` keeps the **last `N-1`
  frames** between cycles, by design: the callback must be able to read them on
  its next invocation. After the final timestep those frames stay resident until
  `execute_callbacks()` returns: it is the terminal hook and releases every key
  the analysis still desires before it returns, so an ordered shutdown (the
  worker is retired after the analysis) has nothing left to lose.
* The full-chunk path (`precompute=False`) keeps whole `deisa-ndarray-*` chunks
  for those frames; the precompute path keeps only the small per-bridge
  `deisa-<array>-partial-*` keys. A wide window on a large array is therefore a
  deliberate, visible memory cost — pick the window you can afford.
* Nothing in `Deisa` accumulates per timestep. A key count that grows with the
  timestep number is a bug, not the window.

## Who holds the data

Publish, delivery and release are three separate reference transfers
(`src/deisa/dask/bridge.py`, `src/deisa/dask/deisa.py`):

1. **Bridge publish.** Rank 0 scatters the chunk/partials to workers and sends
   `client-desires-keys` for every scattered key under the pseudo-client
   `CLIENT_KEY = "deisa"` (`bridge.py:523`, in
   `Bridge._publish_metadata`; comment: "keep a reference on keys
   until reception in topic handler"). `log_event` then publishes the metadata
   payload that names those same keys.
2. **Topic handler.** On reception, `Deisa.__update_futures_ownership`
   (`deisa.py:1052`) tells the scheduler that the *real* client now desires the
   keys, and releases the pseudo-client's desire in the same breath. This
   transfer is what makes the client-side `Future` objects, and only they,
   decide the lifetime of the keys.
3. **Window eviction.** The received array (or its precompute dispatch view) is
   appended to the callback's window `deque` (`deisa.py:974`,
   `entry["window"].append(...)`). When the callback
   completes, `_free_windows` (`deisa.py:1013-1017`) pops the oldest frame. The
   popped `DeisaArray` dies, its futures die, `Client._release_key` sends
   `client-releases-keys`, and the scheduler evicts the data.

Step 3 runs as an asyncio *done-callback* on the callback task
(`task.add_done_callback(_free_windows)`, `deisa.py:1021`), registered
outside the `try/except` that catches callback exceptions
(`deisa.py:1008-1011`). **A callback that raises still evicts its frame** — an
exception cannot pin data.

This hand-off is intentional: `b13fbba` ("better handling of future life
cycle") removed the older explicit `client_releases_keys(..., client=CLIENT_KEY)`
and replaced it with the ownership transfer, so that the release point is the
window eviction and nothing else. The `client.persist(...)` calls in the topic
handler (`deisa.py:807` for the precompute reductions, `deisa.py:825` for the
full chunk) are a *mid-callback* keep-alive: they stop the scheduler from garbage
collecting data between two reductions of the same callback invocation. They are
not the retention source — removing `persist` leaves the retained-key plateau
unchanged (measured, see below).

## Measured behaviour

LocalCluster, 2 workers × 2 threads, FakeComm bridges, 64×64 array on a 2×2
grid (32 KB per full chunk, 32 B per partial), 10–12 timesteps:

| Configuration | Resident `deisa` data keys between cycles |
| --- | --- |
| precompute, `window=1`, `arr.sum()` + `arr.max()` | 0 (only the handshake actor) |
| precompute, `window=3`, reads the newest frame | 16 partial keys = `(3-1)` frames × 8 partials; 8 evicted and 8 admitted per timestep |
| precompute, `window=1`, callback raises after computing, every timestep | 0 (only the handshake actor) |
| precompute, `window=3`, callback raises after computing, every timestep | 16 partial keys — the same plateau as a callback that returns; the exception neither pins nor keeps extra frames |
| full-chunk, `window=3` | 8 chunk keys = `(3-1)` frames × 4 chunks |
| precompute, `window=3`, `client.persist` disabled | 16 partial keys — same plateau |
| precompute, `window=3`, ownership transfer disabled | **8 new keys per timestep, never released** (9 → 17 → 25 → 33 → 41 → 49) |

The last row is the negative control: it reproduces "data stays in memory and is
never released across timesteps" on demand, and shows the growth is *per
timestep*, unlike the window plateau.

Example-shaped run (4 MPI ranks, `Window("temperature", 3)` + `precompute=False`
on `temperature`, precompute with `window=1` on `pressure`): the state at the end
of the timestep loop is identical after 15 and after 40 timesteps — 8
`deisa-ndarray-*` keys of 8192 B (65 584 B, the two remaining `temperature`
window frames) plus the handshake actor; `execute_callbacks()` then releases
those two frames before it returns, so the analysis reaches its client close
with no `deisa` data key resident. During the run the resident count oscillates (13 → ~45 keys) while the
analysis drains events that the simulation produced faster than the callbacks
consumed them, then settles back to the window plateau. It never grows with the
timestep number.

## Diagnosing growth

Two scheduler facts are enough to tell the window apart from a leak:

* **Key identity.** Window frames rotate: at every timestep, as many keys
  disappear as appear. Leaked keys stay forever, so the "first seen at
  timestep" age histogram grows a new outermost bucket every timestep.
* **The pseudo-client's desires.** Between cycles, the `"deisa"` client entry in
  `scheduler.clients` must want **zero** keys. A non-zero, non-decreasing count
  means keys were published as desired but never handed over.

That hand-over is the invariant to keep: **every key named in the
`client-desires-keys` message sent by `Bridge._publish_metadata`
(`bridge.py:523`) must appear in the `log_event` payload for the same send**,
otherwise `__update_futures_ownership` (`deisa.py:1052`) never sees it and the
pseudo-client pins it for the lifetime of the scheduler. In the paths exercised
above (full-chunk, precompute scalar/mean/moment/pca, `window=1` and
`window=3`) the sets match and the pseudo-client's wants return to zero on every
cycle.

## Where to look

Line numbers are for this revision of `feature/grafana-export`; the symbol names
are the stable anchors if the numbers drift again.

| Concern | Location |
| --- | --- |
| desire under `CLIENT_KEY` | `Bridge._publish_metadata`, `bridge.py:523` |
| ownership transfer | `Deisa.__update_futures_ownership`, `deisa.py:1052` |
| window deque | append `deisa.py:974`; pop in `_free_windows`, `deisa.py:1013-1017` |
| mid-callback keep-alive | `client.persist`, `deisa.py:807` (precompute), `deisa.py:825` (full chunk) |
| callback exception handling | `deisa.py:1008-1011`, `_handle_callback_exception` `deisa.py:1041` |
