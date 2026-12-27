"""
Nonuniform Grid Example
=======================

This example demonstrates variable-resolution FDTD grids in strata_fdtd v0.2:
- Fine resolution near the source region at the center of the domain
- Geometric cell stretching along the propagation axis
- Significant cell-count and memory reduction vs. an equivalent uniform grid
- CFL timestep calculation governed by the finest cell spacing
"""

import numpy as np

from strata_fdtd import FDTDSolver, GaussianPulse, NonuniformGrid, PML

# Create a nonuniform grid using geometric stretch along z:
# Fine 0.5 mm cells near the center, growing by 2% per cell toward the z-edges.
grid = NonuniformGrid.from_stretch(
    shape=(100, 100, 200),
    base_resolution=0.5e-3,  # 0.5 mm finest cells
    stretch_x=1.0,           # Uniform in x (50 mm extent)
    stretch_y=1.0,           # Uniform in y (50 mm extent)
    stretch_z=1.02,          # 2% geometric growth per cell in z (~319 mm extent)
    center_fine=True,        # Finest cells at center
)

extent = grid.physical_extent()
print(f"Grid shape: {grid.shape}")
print(f"Min cell spacing: {grid.min_spacing * 1e3:.3f} mm")
print(f"Max cell spacing: {grid.max_spacing * 1e3:.3f} mm")
print(f"Stretch ratio (z): {grid.stretch_ratio[2]:.2f}")
print(f"Physical extent: ({extent[0]*1e3:.1f}, {extent[1]*1e3:.1f}, {extent[2]*1e3:.1f}) mm")

# Compare cell count against a uniform 0.5 mm grid spanning the same physical volume
equiv_uniform_z = int(np.ceil(extent[2] / grid.min_spacing))
equiv_uniform_cells = grid.shape[0] * grid.shape[1] * equiv_uniform_z
nonuniform_cells = int(np.prod(grid.shape))
savings_pct = (1.0 - nonuniform_cells / equiv_uniform_cells) * 100.0
print(f"Equivalent uniform 0.5 mm cells: {equiv_uniform_cells:,}")
print(f"Nonuniform grid cells: {nonuniform_cells:,} ({savings_pct:.1f}% fewer cells)")
print()

# Create solver and PML absorbing boundaries
solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))

# Place a 50 kHz Gaussian pulse in the fine-resolution center region
source = GaussianPulse(
    position=(0.025, 0.025, 0.159),
    frequency=50e3,
    amplitude=1000.0,
)
solver.add_source(source)

# Add probes spanning the fine, transition, and coarse z-regions
solver.add_probe("near_fine", position=(0.025, 0.025, 0.163))
solver.add_probe("mid_transition", position=(0.025, 0.025, 0.185))
solver.add_probe("far_coarse", position=(0.025, 0.025, 0.225))

duration = 2.5e-4  # 250 microseconds
num_steps = int(np.ceil(duration / solver.dt))

print(f"Timestep: {solver.dt:.2e} s (set by min spacing)")
print(f"Number of steps: {num_steps}")
print("Grid spacing along z-axis (selected cells):")
for idx in [0, 25, 50, 75, 100, 125, 150, 175, 199]:
    print(f"  Cell {idx:3d}: dz = {grid.dz[idx] * 1e3:.3f} mm")

solver.run(duration=duration, output_file="results.h5")
print("Simulation complete -> results.h5")
