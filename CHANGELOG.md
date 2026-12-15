# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Types of changes:

- `Added` for new features.
- `Changed` for changes in existing functionality.
- `Deprecated` for soon-to-be removed features.
- `Removed` for now removed features.
- `Fixed` for any bug fixes.
- `Security` in case of vulnerabilities.

## [Unreleased]

### Added

- `deisa.dask.bridge`: added `Bridge._get_workers()` to retrieve workers from the scheduler and add 'hostname' to enable
  hostname filtering. Strategy is now: local workers first, if no workers are available, select all workers.

- Metric export to Grafana, client-side only: `Deisa(export=...)` taking `None` (default, fully inert) or an
  `Exporter` instance configured through its own constructor — `Deisa(export=Prometheus(port=9100))`,
  `Deisa(export=Influx(path="/scratch/run17/deisa.inp", flush_every=64))`; there is no string backend name and
  there are no `export_*` tuning kwargs on `Deisa`, so a non-`Exporter` value is a `TypeError` — plus the
  `deisa.export(key, value, *, timestep=...)` callback API for user-defined metrics (auto-tagged with the running
  `callback` and the triggering `array`). New `deisa.dask.export` package: the `Exporter` ABC (fail-fast `start()`,
  log-and-degrade `stop()`/`export()`), the thread-safe `SampleStore` keyed by `(key, timestep)` (last-write-wins
  duplicates, debug log), `Prometheus` (stdlib HTTP `/metrics` endpoint backed by the optional
  `prometheus_client`, gauges labeled `callback`/`array`) and `Influx` (InfluxDB line protocol appended to
  a file, batched by `flush_every`, `timestep` as a tag, no extra dependency). Built-in client-side metrics,
  recorded where the Deisa client already observes a cycle: `deisa_timestep{array}`,
  `deisa_timestep_lag_seconds`, `deisa_chunks_received_total{array}`, `deisa_chunks_received_bytes_total{array}`,
  `deisa_callback_duration_seconds{callback}` and `deisa_callback_exceptions_total{callback}`, the latter also
  emitted with its cumulative value (0 until the first failure) for every finished callback so a clean run shows
  0 instead of "No data" in Grafana. Dask's own
  scheduler/worker `dask_*` metrics are documented, not re-exposed. New optional extra `deisa-dask[metrics]`
  (`prometheus_client`).
- Metric export example and dashboard: new `example/grafana/` (simulation, exporting analysis, launcher,
  Prometheus scrape config, Docker Compose stack, provisioned Grafana datasource/dashboard, post-run Influx
  ingest script) and a bundled Grafana dashboard JSON (timestep gauges, lag, callback duration/exceptions,
  chunks/bytes, user-metric panels, Dask scheduler/worker panels reused from dashboard #11522). The pressure
  panel plots `pressure_sum` and `pressure_max` on two axes — `pressure_max` on the right one — because a
  single-cell maximum is orders of magnitude smaller than the sum over the rank grid and would otherwise be
  flattened onto the baseline. New
  "Metrics & Grafana" docs page covering the three run environments (local stack, user cluster, restricted
  supercomputer with the Influx file backend), the `deisa.export` contract (explicit required timestep,
  validation, error policy) and the `deisa-dask[metrics]` extra.
- Metric export example: `example/grafana/` runs unchanged under Docker and Podman — the Prometheus/Grafana
  compose services use host networking, so nothing is addressed by container name and Podman needs no
  `aardvark-dns` (the previous bridge setup failed with `lookup prometheus on 10.89.0.1:53: server misbehaving`);
  scrape targets and the Grafana datasource are plain `localhost`. `launch.sh` pins the worker's dashboard port
  (also its `/metrics` port) to `:8788` with `--dashboard-address` — distributed >= 2024 defaults it to `:0`, an
  OS-assigned port, so the `dask-workers` scrape job never landed and the Dask worker panels read "No data".
- `deisa.dask.bridge.send`: zero-copy scatter path when the receiving worker is process-local.

### Fixed

- `deisa.dask.bridge`: the garbage-collected `Bridge` finalizer no longer enters collectives. A bridge finalized
  while its peers are still referenced used to block forever on the world barrier / sub-comm `Free()` (a hang, not an
  error); the finalizer now releases only local resources (the Dask client), and the coordinated close stays on the
  explicit `close()` call.

- precompute: a precomputed `mean`/`var`/`std` on a non-`(2, 1)` rank grid is delivered as a 0-dim scalar again.
  `_make_topic_handler` combined the per-bridge partials with the stub-side `chunk_axis` (which folds only one tier
  axis for a window read -- partials of shape `(1, chunk_width)`) instead of the branch's runtime reduction axes
  `()`, so the callback received an axis partial and `float(latest.mean().compute())` raised `TypeError: only
  0-dimensional arrays can be converted to Python scalars` on every timestep. The combine is now told the delivered
  array's reduction geometry and finalizes a full reduction to a true 0-dim scalar; `example/grafana`'s
  `pressure_callback` is unaffected in value, only in shape.
- export: `Influx` is thread-safe. `Deisa` writes samples from its callback threads and from the event
  loop, and `_export`/`_flush` mutated the buffer, the file handle and `lines_written` unlocked, so a batch could
  be written twice and a concurrently appended line cleared unwritten (2 threads x 6000 samples produced 6016 ILP
  lines; the shipped example's evidence file already contained three duplicated points). All of it now happens
  under one lock, and `Exporter.export` documents that it may be called concurrently.
- export: a Prometheus scrape no longer costs O(run length). `render()` re-rendered every `(key, timestep)` sample
  ever stored (86-134 ms per scrape at 20 000 samples) although only the newest value per series is observable; it
  now renders a latest-per-series view maintained on write (one gauge update per series), the pull backend no
  longer accumulates the change-ordered pending list, and `SampleStore` retains the newest 1024 timesteps by
  default instead of growing without bound.
- export: `deisa_timestep_lag_seconds` is recorded when events pipeline. Arrivals were keyed by array, so an event
  arriving while the previous callback still ran overwrote it and both lag samples were dropped (17 samples where
  24 were expected in the example run); arrivals are now keyed by `(array, timestep)` in a bounded map and consumed
  by the callback of that timestep.
- export: a duplicate `(key, timestep)` reaches the sink as one point, not two. `SampleStore.write` kept the new
  wall-clock timestamp when a slot was rewritten, so InfluxDB stored two conflicting values for one
  `(measurement, timestep)`; the rewritten record now keeps the original record timestamp, so the sink overwrites
  the point (last-write-wins, as documented).
- export: export options live on the backend constructors, so a misspelled one is a `TypeError` at the
  `Prometheus(...)` / `Influx(...)` call rather than a silently inert client, and `Deisa` rejects any
  non-`Exporter` `export=` value (e.g. the earlier `Deisa(export="prometheus", export_port=9100)` form) with a
  corrective example. `deisa.export` also rejects complex and string values instead of truncating/parsing them,
  and the callback path no longer touches the export context or the clock when export is disabled.
- export: `Prometheus` no longer hangs the exiting process. Its `_stop` waited for the `serve_forever`
  loop to acknowledge `shutdown()`, which never happens when the exporter is stopped from `Deisa.__del__` during
  interpreter finalization (a script that just exits after `execute_callbacks()`); the socket is now closed without
  waiting when the loop cannot answer, and the normal stop path still asks the live loop to stop.
- Bridge: internal clients no longer become the process-wide Dask default (`set_as_default=False`); `_get_actor`
  scopes its client with `as_current()` because `Lock` resolves from the current client.
- Bridge: an idle client that lost its scheduler now closes itself instead of holding the global scheduler
  config through the reconnect window.
- Deisa: the client no longer becomes the process-wide default (`set_as_default=False`); registered callbacks
  run inside `client.as_current()` so a bare `.compute()` resolves to the client owning the delivered futures.
- test: `reset_dask_scheduler` fixture now actually restores `dask.config["scheduler"]` after each test.

### Changed

- deps: add `mergeable-pca>=0.1.1`. 0.1.1 fixes `MergeablePCA._as_2d`, which used
  `da.moveaxis(X, range(ndim), perm)` for the Dask-side flatten; `moveaxis` applies the INVERSE permutation, so for
  non-involutive axis orders 0.1.0 silently scrambled samples and features (exact only on involutions) instead of
  raising. It is now `da.transpose(X, axes=perm)` and bit-exact for every axis order.
- getting-started: add feedback (`bridge.get()` and `deisa.set()`)
- `deisa.dask.bridge.send`: refactor into a _select_workers / _ship_chunk / _publish_metadata pipeline, 
  unifying the single-bridge and gathered publish paths into one implementation (no more _direct_send duplicate)
- `deisa.dask.bridge.send`: zero-copy scatter path cleanup. One scatter primitive (`_scatter_payload`) is the only
  caller of `_better_scatter_to_workers`; `_scatter_full` ships one key and returns the same normalized
  `scatter_result` shape (`future`, `who_has`, `nbytes`) as `_scatter_partials`; the futures topic-event entries
  are born once in `_scatter_partials` and travel unchanged to `_publish_metadata` (the `shape_dtype` sidecar is
  gone). Deleted: `_scatter_blocking`, `_scatter_to_workers_async`, `_build_futures_payload`, and the legacy
  iterator/set/tuple `hash=` input normalization. The `_await_scatter` helper replaces the four duplicated
  client/no-client dispatch sites.
- Metric export example: `example/grafana/` now runs a 60-timestep envelope by default and ends by analysis
  decision — `temperature_callback` sends `stop` back to the simulation once the 3-frame temperature window mean
  stops moving, so the simulation breaks out of its loop and the launcher shuts down gracefully (the
  `DEISA_EXAMPLE_TIMESTEPS` loop bound stays as the safety net). The stop detector is self-scaling
  (`StabilityMonitor`): it fires when the window mean's per-step relative change drops below `--stop-fraction`
  (default `0.1`) of the largest change seen so far, for `--stop-patience` consecutive full-window steps, so it
  fires at the turnaround of any envelope length without recalibration. The previous fixed `STOP_DELTA` threshold
  had to be recalibrated per envelope: the 2e-3 value calibrated for 60 steps fired at t=4 on a 1000-step run,
  where every early step is already below it. The detector is now importable and unit-tested without Deisa
  (`test/test_grafana_stability.py`).

## [0.7.1]

### Added

- `deisa.dask.bridge.send`: a distributed array registered without `chunk_position` gets it derived from the
  communicator topology — Cartesian coordinates on a cart sub-communicator, otherwise the rank's row-major tile index
  on a uniform grid; distributions that cannot be derived (uneven chunks, topology mismatch) require an explicit
  position and raise.

### Changed

- `deisa.dask.deisa`: chunk positions are explicit and never guessed. Duplicate/degenerate chunk positions are now
  rejected loudly (both in the full-chunk tiler and in the precompute path) and the uniform-grid fallback inference
  is removed: no more row-major position nesting by stride, grid extent from `global_shape // chunk_shape`, or tile
  count inferred the same way.

### Fixed

- Bridge: the task-branch prefetch in `__init__` now runs on every rank instead of world rank 0 only. The prefetch
  broadcasts once per array on that array's own sub-communicator, i.e. it is a collective, but only rank 0 entered
  it there; the other ranks reached the same broadcasts later, lazily, from `send()`. With a single array shared by
  every rank that mismatch happened to pair up and complete, which hid the bug. With two or more shared arrays it
  deadlocked for good: rank 0 broadcast the arrays in sorted order while the simulation sent them in its own order,
  so each rank waited on a different array's communicator and the run never started. The prefetch now runs on all
  ranks after the post-registration barrier, so every rank enters the same sorted sequence of collectives.
- `deisa.dask.bridge`: each gathered piece keeps its own chunk shape and dtype instead of inheriting the root's chunk
  geometry, so an uneven MPI chunk distribution no longer mis-tiles the reconstructed array.
- `deisa.dask.deisa`: the full-chunk tiler places every gathered piece by its own chunk position instead of assuming
  a uniform grid, so arrays distributed with uneven chunk sizes reconstruct correctly.

## [0.7.0]

### Added

- CI: continuous benchmark using Bencher.
- Bridge-local precompute: callbacks whose compute operations are chunk-local reductions (`sum`, `mean`, `var`, `std`, 
  `min`, `max`, `prod`) are analyzed at registration time and shipped to Dask workers as small per-bridge partials 
  instead of the full array chunk. Branches are registered per array, so a multi-array callback gets one branch set per 
  array. Expressions whose reduction depends on another reduction's output are refused with`UnsupportedReductionError`.
- `deisa.dask.mergeable_pca`: exact mergeable PCA primitives. A local summary of one data block (`n_samples`, `mean`,
  `components`, `singular_values`) merges with another summary into the exact summary of their
  union, without either source sample ever reaching a merge node, so only a compact summary has to cross a process or
  network boundary. `merge_tree` reduces summaries with a balanced pairwise tree. The merge algebra is classical and is
  attributed as such in the module docstring: the between-block mean-correction term is the Chan-Golub-LeVeque (1979)
  covariance merge and the merge-and-truncate tree shape is Qin & Yan (arXiv:1601.07010) / Kjolstad, Demmel et al.
  (arXiv:1710.02812).
- `deisa.dask.mergeable_pca.MergeablePCA`: a scikit-learn-style PCA estimator for Dask arrays, built on those
  primitives. `fit` reduces one `local_pca` summary per input block with a balanced tree of `merge_pca` tasks, so no
  source sample reaches a merge node and the result is the exact batch PCA at full local rank. `local_rank=R`
  truncates each leaf summary to rank `R` before merging, shrinking what crosses a process boundary at the cost of a
  retained subspace that drifts from the batch one. `fit` refuses rather than approximates: input that is not 2D, a
  feature dimension split across chunks, a zero-size axis, or an `n_components` above the achievable rank each raise a
  `ValueError` naming the condition and the remedy. `_fit_dask_delayed` builds the tree WITHOUT computing and returns a
  real Dask graph, so it can be inspected or `.visualize()`d; `_fit_dask` is the `.compute()` on top. The merged root
  summary is kept as `_summary_` for further merging (and for the bridge to emit), separate from the truncated public
  `components_` / `singular_values_` / `explained_variance_`, so nothing destroys mergeability mid-tree.
- `Bridge.send()` now additionally handles 0D ndarray and 1D `ndarray` of size 1 as the timestep argument type.

### Changed

- `mpi4py` is now a required dependency.

### Fixed

- Bridge: `asyncio.run()` is no longer called with a running event loop. On the no-client path
  (`_scatter_full`, `_scatter_partials`), a loop left running on the calling thread during teardown made
  `asyncio.run` raise `RuntimeError: asyncio.run() cannot be called from a running event loop`, surfacing as
  spurious "Error while closing bridges" errors during teardown. The scatter path now runs the coroutine through
  `Bridge._run_async`: `asyncio.run` when the thread has no running loop, otherwise
  `deisa.dask.utils.run_coro_on_private_loop`, which hosts a fresh loop on a short-lived worker thread (blocking
  the caller's running loop would deadlock, since a running loop cannot be re-entered).
- Missing first callback(s) due to not waiting for `Deisa.execute_callbacks()`
- Deisa: avoid exceptions raised from `__del__()`

## [0.6.3]

### Added

- CI: run mpi tests against openmpi and mpich.
- benchmark: time-to-callback. Measure the time between `Bridge.send()` and the execution of a callback.
- Define Ruff code format.
- CI: check code format and style using Ruff linter.
- check monotonically increasing timestep in callbacks.

### Fixed

- Deisa `execute_callbacks` block until all callbacks complete.
- Deisa `_free_windows` concurrency issue.
- inconsistent iteration in callback data.

## [0.6.2]

### Fixed

- Bridge `_gather_global_metadata` now return a sorted list of _global_array_names.
  This fixes `_setup_array_comms` not seeing the same list order.

## [0.6.1]

### Changed

- move `pytest.ini` to the repo root.
- add non-distributed array in mpi test.

### Fixed

- Non-distributed arrays are now handled correctly.
- Bridge.send `update_workers` now uses the sub-communicator.
- CI: install `mpi4py` and `openmpi` together using pip.

## [0.6.0]

### Added

- documentation website
- getting started example code
- feature: per-array communicator.
  This feature also enables the handling of non-distributed arrays.
- optimize: zero-copy Bridge.send() when local worker.

## [0.5.1]

### Added

- codemeta.json

### Changed

- replace the setup.py by a pyproject.toml
- use chunk position from arrays_metadata instead of the chunk position from the bridge communicator

### Fixed

- UserWarning: Client desires key but key is unknown

## [0.5.0]

### Added

- constants.py: to regroup constants
- Deisa.__del__: to cleanup stored Futures

### Changed

- set minimal dask version to 2024.9.0
- rename Bridge.send's iteration argument to timetep
- bridge.send: per bridge id and iteration round-robin over the workers so that data is not scattered to the same worker
- use barrier instead of gather in bridge close
- bridge.execute_callbacks: wait for all tasks to finish before closing
- prefix Future keys with `KEY_PREFIX` to help identify associated tasks
- use a `weakref` inside the topic handler to avoid circular references
- move constants from `deisa.py` to `constants.py`

## [0.4.1]

### Removed

- dependency on `uuid`

## [0.4.0]

### Added

- logger
- `pytest-timeout` to stop tests that can hang
- MPI tests
- Communicator to Bridge (DaskComm, MPIComm)
- Option to select worker to scatter data to
- `_get_actor` helper function in utils to start a singleton Actor
- `pytest.ini`
- Option to update the worker list, before `send()`, on a Bridge using `update_worker`
- Option to filter the worker list, before `send()`, on a Bridge using `filter_worker`
- DeisaArray wrapper to unify handling of Dask array and iteration
- Dependency on mpi4py
- `Deisa.execute_callbacks`: unblock bridges, execute callbacks and wait for bridges to close
- `utils.build_deisa_array()` to build a DeisaArray from a Dask Array
- Deisa decorator to register callbacks

### Changed

- Bump `deisa-core` to `0.5.0`
- Update Deisa ctor and Bridge ctor to comply with `deisa-core` 0.5.0
- Change callback logic to use native `asyncio` and Dask event mechanism
- Replace client.scatter by custom scatter that limits communication to the scheduler
- Move `get_connection_info` to utils
- set Client `heartbeat_interval` to `sys.maxsize`
- Change `TestSimulation` to use `asyncio` to run `bridge.send`
- Gracefully stop bridges. Deisa waits for all bridges to close
- Feedback is sent from Deisa to the Bridges
- Single Dask Client, no matter how many Bridges. Bridge id=0 handles comm with scheduler
- Bridge.close() now takes a timestep
- `get_client` and `get_connection_info` now pass args and kwargs to the Client ctor

### Fixed

- Handshake protocol throwing a `TimeoutError`.

### Removed

- Deisa.close() is no longer needed due to changes with handshake
- Deisa.delete() is no longer needed

### Deprecated

- Deisa.unregister_callback will be removed in version 1.0.0
