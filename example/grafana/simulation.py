"""Simulation side of the Grafana export example.

A 4-rank MPI simulation on a 2x2 Cartesian grid. Each rank owns one quarter of a
64x64 global grid and sends two fields per timestep:

- ``temperature``: two hot spots (one large and bright, one smaller and cooler)
  that travel across the grid in opposite directions while the large one spreads
  and cools. Both the global sum and the peak have a visible trend -- the sum
  rises for the first two thirds of the run, peaks, then falls -- so the
  dashboard's per-frame ``temperature_sum`` and its window mean are not flat
  lines and do not track each other.
- ``pressure``: a wave packet whose envelope crosses the domain while its
  amplitude pulses, so ``pressure_sum`` and ``pressure_max`` move too.

The fields exist to give the analysis something to reduce and export; the
interesting half of this example is ``analysis.py``, which streams reduction
results into Prometheus or an Influx line-protocol file. Run it through
``launch.sh`` (or read ``README.md`` here) rather than directly: it needs a
running Dask scheduler whose address is in ``DEISA_DASK_SCHEDULER_ADDRESS``.
"""

import os
import time

import numpy as np
from mpi4py import MPI

from deisa.dask import Bridge

# Upper bound of the bounded loop, i.e. the safety net: the analysis normally stops the run earlier. Wall time is
# dominated by fixed startup (launcher sleeps, MPI/Dask bring-up, the bridge handshake), so 60 steps take about 35 s
# and 100 steps about 40 s -- raising this lengthens the demo only a little.
nb_timesteps = int(os.getenv("DEISA_EXAMPLE_TIMESTEPS", "60"))  # max number of iterations
global_grid_size = (64, 64)
mpi_parallelism = (2, 2)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

assert size == 4, "This example requires 4 ranks"

print(f"[{rank}] Hello from simulation. comm size={size}", flush=True)

dims = MPI.Compute_dims(size, len(global_grid_size))
cart_comm = comm.Create_cart(dims)
rank_coords = cart_comm.Get_coords(rank)

nx_local = global_grid_size[0] // mpi_parallelism[0]
ny_local = global_grid_size[1] // mpi_parallelism[1]

# indices for this rank
x_start = rank_coords[0] * nx_local
x_end = (rank_coords[0] + 1) * nx_local
y_start = rank_coords[1] * ny_local
y_end = (rank_coords[1] + 1) * ny_local

x_full = np.linspace(-1, 1, global_grid_size[0])
y_full = np.linspace(-1, 1, global_grid_size[1])

x_local = x_full[x_start:x_end]
y_local = y_full[y_start:y_end]

X, Y = np.meshgrid(x_local, y_local, indexing="ij")

# One metadata entry per array: the bridge only accepts arrays declared here.
arrays_metadata = {
    name: {
        "global_shape": global_grid_size,
        "chunk_shape": tuple(g // p for g, p in zip(global_grid_size, mpi_parallelism)),
        "chunk_position": rank_coords,
    }
    for name in ("temperature", "pressure")
}

bridge = Bridge(comm=comm, arrays_metadata=arrays_metadata)

# The timestep the closed bridge is labelled with: the last one this run actually produced. It is ``nb_timesteps - 1``
# when the bounded loop runs out, and the timestep the analysis' feedback stopped us at when it breaks early.
final_timestep = nb_timesteps - 1

for ts in range(nb_timesteps):
    print(f"[{rank}] Sending timestep {ts}", flush=True)

    # ``progress`` goes 0 -> 1 over the run; the two spots cross the domain in opposite directions, so a panel
    # refreshed per timestep shows motion rather than a fixed bump.
    progress = ts / max(nb_timesteps - 1, 1)

    # Main hot spot: travels left -> right along an arc, spreads out (sigma grows) and cools (amplitude decays).
    hot_x = -0.7 + 1.4 * progress
    hot_y = 0.55 * np.sin(np.pi * progress)
    hot_sigma = 0.18 + 0.14 * progress
    hot_amplitude = 120.0 * (1.0 - 0.55 * progress)
    hot_spot = hot_amplitude * np.exp(-((X - hot_x) ** 2 + (Y - hot_y) ** 2) / (2 * hot_sigma**2))

    # Secondary, cooler spot: smaller, does not spread, travels right -> left.
    cool_x = 0.7 - 1.4 * progress
    cool_y = -0.45 * np.cos(np.pi * progress)
    cool_spot = 35.0 * (1.0 - 0.35 * progress) * np.exp(-((X - cool_x) ** 2 + (Y - cool_y) ** 2) / (2 * 0.13**2))

    # Background + two spots: the global sum rises while the hot spot spreads, then falls as it cools, so
    # ``temperature_sum`` has a trend and its 3-frame window mean lags behind it.
    temperature = 1.0 + hot_spot + cool_spot

    # Pressure wave packet: its envelope crosses the domain while its amplitude pulses, so the per-frame mean and
    # max both move instead of sitting on a constant.
    phase = 0.25 * ts
    packet = np.exp(-((X - (-0.9 + 1.8 * progress)) ** 2) / (2 * 0.3**2)) * np.exp(-(Y**2) / (2 * 0.5**2))
    pressure = 1.0 + (0.25 + 0.05 * ts) * np.sin(2.0 * np.pi * (X - phase)) * packet

    bridge.send("temperature", temperature, timestep=ts)
    bridge.send("pressure", pressure, timestep=ts)

    # Retrieve the stop signal. When `timestep` is not provided, `get` returns the full dequeue.
    stop = bridge.get("stop")  # `get` is non-blocking.
    print(f"[{rank}] Received stop={stop} at timestep {ts}", flush=True)
    if any(stop):
        # The analysis decided the run is done (window-mean stabilization): leave the bounded loop early.
        final_timestep = ts
        print(f"[{rank}] Analysis asked to stop at timestep {ts}", flush=True)
        break
    time.sleep(0.1)

bridge.close(timestep=final_timestep)
