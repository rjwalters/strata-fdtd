"""
Strata FDTD Simulation Template
===============================

Starter template for creating custom 3D acoustic FDTD simulations with
strata_fdtd v0.2:
- UniformGrid domain setup and resolution guidelines
- Optional SDF geometry and PorousMaterial / library absorber assignment
- FDTDSolver with PML absorbing boundaries
- GaussianPulse excitation and named pressure probes
"""

import numpy as np

from strata_fdtd import (
    Box,
    FDTDSolver,
    GaussianPulse,
    PML,
    UniformGrid,
)
from strata_fdtd.geometry import MaterializedGeometry
from strata_fdtd.materials import PorousMaterial

# =============================================================================
# 1. GRID SETUP
# =============================================================================

# Choose resolution so the shortest wavelength of interest spans >= 10-15 cells
grid = UniformGrid(
    shape=(100, 100, 100),  # (nx, ny, nz) cells
    resolution=1e-3,        # 1 mm cell size -> 10 cm x 10 cm x 10 cm domain
)

print(f"Grid shape: {grid.shape}")
print(f"Resolution: {grid.resolution * 1e3:.2f} mm")
print(f"Physical extent: {grid.physical_extent()} m")
print()

# =============================================================================
# 2. GEOMETRY & MATERIALS
# =============================================================================

# Wrap the air domain in MaterializedGeometry and place a porous absorber slab
domain = Box(center=(0.05, 0.05, 0.05), size=(0.10, 0.10, 0.10))
absorber_slab = Box(center=(0.06, 0.05, 0.05), size=(0.015, 0.06, 0.06))
porous_foam = PorousMaterial(
    name="melamine_foam",
    flow_resistivity=12000.0,
    porosity=0.98,
    tortuosity=1.02,
)

geometry = MaterializedGeometry(domain)
geometry.set_material(absorber_slab, porous_foam)

# =============================================================================
# 3. SOLVER & BOUNDARIES
# =============================================================================

solver = FDTDSolver(grid=grid)
solver.set_geometry(geometry)
solver.add_boundary(PML(depth=10))

# =============================================================================
# 4. SOURCES & PROBES
# =============================================================================

frequency = 20e3  # 20 kHz (~17.2 cells per wavelength at 1 mm resolution)
source = GaussianPulse(
    position=(0.025, 0.05, 0.05),
    frequency=frequency,
    amplitude=1000.0,
)
solver.add_source(source)

solver.add_probe("incident", position=(0.040, 0.05, 0.05))
solver.add_probe("transmitted", position=(0.080, 0.05, 0.05))

# =============================================================================
# 5. SIMULATION INFO & EXECUTION
# =============================================================================

duration = 3e-4  # 300 microseconds
num_steps = int(np.ceil(duration / solver.dt))
wavelength = solver.c / frequency
cells_per_wavelength = wavelength / grid.resolution
cfl_number = solver.c * solver.dt / grid.min_spacing

print("=" * 60)
print("SIMULATION PARAMETERS")
print("=" * 60)
print(f"Timestep: {solver.dt:.2e} s")
print(f"Number of steps: {num_steps}")
print(f"CFL number: {cfl_number:.3f} (3D stability limit: {1.0 / np.sqrt(3.0):.3f})")
print(f"Source frequency: {frequency / 1e3:.1f} kHz ({cells_per_wavelength:.1f} cells/wavelength)")
print(f"Native C++ backend active: {solver.using_native}")
print("=" * 60)

solver.run(duration=duration, output_file="results.h5")

inc_peak = float(np.max(np.abs(solver.get_probe_data("incident")["incident"])))
tx_peak = float(np.max(np.abs(solver.get_probe_data("transmitted")["transmitted"])))
print(f"Complete -> results.h5 (incident peak: {inc_peak:.2f} Pa, transmitted peak: {tx_peak:.2f} Pa)")
