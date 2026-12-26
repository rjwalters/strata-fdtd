"""
Resonant Cavity Modes
=====================

This example demonstrates standing waves in a rigid-walled rectangular cavity
using strata_fdtd v0.2:
- Rectangular 10 cm x 10 cm x 15 cm air cavity with RigidBoundary walls
- Narrowband GaussianPulse tuned to the (0, 0, 1) fundamental longitudinal mode
- Axial probes capturing pressure antinodes near the walls and the central node
"""

import numpy as np

from strata_fdtd import Box, FDTDSolver, GaussianPulse, RigidBoundary, UniformGrid

# Uniform grid: 100 x 100 x 150 cells @ 1 mm -> 10 cm x 10 cm x 15 cm cavity
grid = UniformGrid(
    shape=(100, 100, 150),
    resolution=1e-3,  # 1 mm
)

cavity = Box(
    center=(0.05, 0.05, 0.075),
    size=(0.10, 0.10, 0.15),
)

solver = FDTDSolver(grid=grid)
solver.set_geometry(cavity)
solver.add_boundary(RigidBoundary())

# Fundamental longitudinal mode (0, 0, 1): f = c / (2 * Lz) for Lz = 0.15 m
fundamental_freq = solver.c / (2.0 * 0.15)  # ~1143.3 Hz

# Excite near z = 15 mm wall at the fundamental resonance frequency
source = GaussianPulse(
    position=(0.05, 0.05, 0.015),
    frequency=fundamental_freq,
    bandwidth=0.4 * fundamental_freq,
    amplitude=100.0,
)
solver.add_source(source)

# Probes distributed along the cavity z-axis (center z = 0.075 m is a pressure node for mode 0,0,1)
solver.add_probe("z_25mm", position=(0.05, 0.05, 0.025))
solver.add_probe("z_50mm", position=(0.05, 0.05, 0.050))
solver.add_probe("z_75mm_node", position=(0.05, 0.05, 0.075))
solver.add_probe("z_100mm", position=(0.05, 0.05, 0.100))
solver.add_probe("z_125mm", position=(0.05, 0.05, 0.125))

duration = 2.5e-3  # 2.5 ms (~2.9 fundamental periods)
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print(f"Cavity dimensions: {grid.physical_extent()} m")
print(f"Fundamental (0,0,1) frequency: {fundamental_freq:.1f} Hz")
print(f"Period: {1.0 / fundamental_freq * 1e3:.2f} ms")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")

solver.run(duration=duration, output_file="results.h5")

end_rms = float(np.sqrt(np.mean(solver.get_probe_data("z_125mm")["z_125mm"] ** 2)))
node_rms = float(np.sqrt(np.mean(solver.get_probe_data("z_75mm_node")["z_75mm_node"] ** 2)))
print(f"RMS pressure near end wall (z=125 mm): {end_rms:.3f} Pa vs. center node (z=75 mm): {node_rms:.3f} Pa")
