"""
Basic Gaussian Pulse Propagation
================================

This example demonstrates fundamental FDTD concepts with strata_fdtd v0.2:
- Creating a UniformGrid computational domain
- Configuring an FDTDSolver with PML absorbing boundaries
- Adding a broadband GaussianPulse acoustic source
- Recording pressure time series at a downstream probe

Estimated runtime: <10 seconds (native backend) / ~1 minute (Python backend)
"""

import numpy as np

from strata_fdtd import FDTDSolver, GaussianPulse, PML, UniformGrid

# Create uniform grid
# Shape: 100 x 100 x 100 cells @ 1 mm resolution -> 10 cm cube
grid = UniformGrid(
    shape=(100, 100, 100),
    resolution=1e-3,  # 1 mm
)

# Create FDTD solver and add 10-cell PML absorbing boundaries
solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))

# Add Gaussian pulse source (40 kHz ultrasound) near the left face
source = GaussianPulse(
    position=(0.02, 0.05, 0.05),
    frequency=40e3,  # 40 kHz
    amplitude=1000.0,  # 1000 Pa peak
)
solver.add_source(source)

# Add pressure probe near the right face (60 mm downstream from source)
solver.add_probe(
    "receiver",
    position=(0.08, 0.05, 0.05),
)

# Run long enough for the pulse (~343 m/s) to cross the 10 cm domain
duration = 3e-4  # 300 microseconds
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print(f"Physical extent: {grid.physical_extent()} m")
print(f"Timestep: {solver.dt:.2e} s")
print(f"Number of steps: {num_steps}")
print(f"Using native backend: {solver.using_native}")

solver.run(duration=duration, output_file="results.h5")

trace = solver.get_probe_data("receiver")["receiver"]
print(f"Recorded {len(trace)} samples (peak pressure: {float(np.max(np.abs(trace))):.2f} Pa)")
