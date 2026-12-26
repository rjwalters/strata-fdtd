"""
Two-Source Interference Pattern
===============================

This example demonstrates coherent wave superposition and interference fringes
using strata_fdtd v0.2:
- Two in-phase narrowband 10 kHz tone-burst sources separated by ~3 wavelengths
- Constructive interference along the perpendicular bisector
- Periodic constructive and destructive fringes across transverse probe lines
"""

import numpy as np

from strata_fdtd import FDTDSolver, GaussianPulse, PML, UniformGrid

# Uniform grid: 150 x 150 x 100 cells @ 1 mm -> 15 cm x 15 cm x 10 cm
grid = UniformGrid(
    shape=(150, 150, 100),
    resolution=1e-3,  # 1 mm
)

solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))

# Two coherent 10 kHz sources separated by ~3 wavelengths (102 mm) along x
frequency = 10e3  # 10 kHz
wavelength = solver.c / frequency  # ~34.3 mm in air
source_separation = 0.102  # ~3 * wavelength

# Explicit source positions centered at y = 75 mm, z = 20 mm
source1 = GaussianPulse(
    position=(0.024, 0.075, 0.020),
    frequency=frequency,
    bandwidth=0.25 * frequency,  # Multi-cycle coherent tone burst
    amplitude=500.0,
)
source2 = GaussianPulse(
    position=(0.126, 0.075, 0.020),
    frequency=frequency,
    bandwidth=0.25 * frequency,
    amplitude=500.0,
)
solver.add_source(source1)
solver.add_source(source2)

# Transverse probes across x at near field (z = 50 mm) and far field (z = 80 mm)
solver.add_probe("near_center_max", position=(0.075, 0.075, 0.050))
solver.add_probe("near_first_null", position=(0.080, 0.075, 0.050))
solver.add_probe("near_first_side_max", position=(0.085, 0.075, 0.050))

n_probes_far = 9
for i in range(n_probes_far):
    x_pos = 0.035 + 0.080 * i / (n_probes_far - 1)
    solver.add_probe(f"far_x_{i}", position=(x_pos, 0.075, 0.080))

fringe_spacing_near = wavelength * 0.030 / source_separation
fringe_spacing_far = wavelength * 0.060 / source_separation

duration = 8e-4  # 0.8 ms (~8 cycles, >27 cm travel)
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print(f"Source frequency: {frequency / 1e3:.1f} kHz (wavelength: {wavelength * 1e3:.2f} mm)")
print(f"Source separation: {source_separation * 1e3:.1f} mm ({source_separation / wavelength:.2f} wavelengths)")
print(f"Expected fringe spacing (z=50 mm): {fringe_spacing_near * 1e3:.2f} mm")
print(f"Expected fringe spacing (z=80 mm): {fringe_spacing_far * 1e3:.2f} mm")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")

solver.run(duration=duration, output_file="results.h5")

center_peak = float(np.max(np.abs(solver.get_probe_data("near_center_max")["near_center_max"])))
print(f"Constructive bisector peak pressure: {center_peak:.2f} Pa")
