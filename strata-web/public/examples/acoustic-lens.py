"""
Acoustic Lens Focusing
======================

This example demonstrates a concentric stepped-index (GRIN) acoustic
metamaterial lens in strata_fdtd v0.2:
- Three concentric Cylindrical refractive zones built with CSG Difference
  and MaterializedGeometry (slower phase speed on-axis delays the central
  wavefront so a planar wave converges to a downstream focus)
- Planar GaussianPulse incident wave (source_type="plane")
- Axial and transverse probe arrays measuring focal gain and beam width
"""

import numpy as np

from strata_fdtd import (
    Box,
    Cylinder,
    Difference,
    FDTDSolver,
    GaussianPulse,
    PML,
    UniformGrid,
)
from strata_fdtd.geometry import MaterializedGeometry
from strata_fdtd.materials import SimpleMaterial

# Uniform grid: 200 x 200 x 150 cells @ 0.5 mm -> 10 cm x 10 cm x 7.5 cm
grid = UniformGrid(
    shape=(200, 200, 150),
    resolution=0.5e-3,  # 0.5 mm
)

# Concentric 3-zone stepped-index GRIN lens centered at (50, 50, 30) mm, thickness 12 mm
domain = Box(center=(0.05, 0.05, 0.0375), size=(0.10, 0.10, 0.075))
z_p1 = (0.05, 0.05, 0.024)
z_p2 = (0.05, 0.05, 0.036)

cyl_outer = Cylinder(p1=z_p1, p2=z_p2, radius=0.024)
cyl_mid = Cylinder(p1=z_p1, p2=z_p2, radius=0.016)
cyl_core = Cylinder(p1=z_p1, p2=z_p2, radius=0.008)

# Matched-impedance effective metamaterial rings (n_eff > 1 toward axis)
mat_outer = SimpleMaterial(name="grin_outer", _rho=1.35, _c=305.0)
mat_mid = SimpleMaterial(name="grin_mid", _rho=1.55, _c=265.0)
mat_core = SimpleMaterial(name="grin_core", _rho=1.80, _c=230.0)

lens_geometry = MaterializedGeometry(domain)
lens_geometry.set_material(Difference(cyl_outer, cyl_mid), mat_outer)
lens_geometry.set_material(Difference(cyl_mid, cyl_core), mat_mid)
lens_geometry.set_material(cyl_core, mat_core)

solver = FDTDSolver(grid=grid)
solver.set_geometry(lens_geometry)
solver.add_boundary(PML(depth=12))

# Planar 40 kHz incident wave launched at z-index 20 (z = 10 mm, before the lens)
frequency = 40e3
source = GaussianPulse(
    position={"axis": 2, "index": 20},
    frequency=frequency,
    bandwidth=0.4 * frequency,
    amplitude=1000.0,
    source_type="plane",
)
solver.add_source(source)

# Axial probes downstream of the lens
solver.add_probe("axial_42mm", position=(0.050, 0.050, 0.042))
solver.add_probe("axial_50mm_focus", position=(0.050, 0.050, 0.050))
solver.add_probe("axial_58mm", position=(0.050, 0.050, 0.058))

# Transverse probes across the focal plane (z = 50 mm)
solver.add_probe("transverse_minus_15mm", position=(0.035, 0.050, 0.050))
solver.add_probe("transverse_minus_8mm", position=(0.042, 0.050, 0.050))
solver.add_probe("transverse_plus_8mm", position=(0.058, 0.050, 0.050))
solver.add_probe("transverse_plus_15mm", position=(0.065, 0.050, 0.050))

duration = 2.6e-4  # 260 microseconds (~89 mm travel in air)
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print("Lens outer diameter: 48.0 mm (3 concentric GRIN zones)")
print(f"Source frequency: {frequency / 1e3:.1f} kHz (wavelength in air: {solver.c / frequency * 1e3:.2f} mm)")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")

solver.run(duration=duration, output_file="results.h5")

focus_peak = float(np.max(np.abs(solver.get_probe_data("axial_50mm_focus")["axial_50mm_focus"])))
wing_peak = float(np.max(np.abs(solver.get_probe_data("transverse_plus_15mm")["transverse_plus_15mm"])))
print(f"Focal peak @ z=50 mm: {focus_peak:.1f} Pa (off-axis +/-15 mm: {wing_peak:.1f} Pa)")
