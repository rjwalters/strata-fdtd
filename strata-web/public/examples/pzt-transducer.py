"""
Piezoelectric Ultrasonic Transducer
===================================

This example models a circular PZT-5 ultrasonic disc transducer radiating
into water using strata_fdtd v0.2:
- PZT-5 ceramic backing disc geometry defined with Cylinder + SimpleMaterial
- CircularMembraneSource aperture driven by a narrowband 300 kHz tone burst
- Axial and off-axis probe array for near-field and directivity analysis
"""

import numpy as np

from strata_fdtd import (
    CircularMembraneSource,
    Cylinder,
    FDTDSolver,
    GaussianPulse,
    PML,
    UniformGrid,
)
from strata_fdtd.materials import SimpleMaterial

# Uniform grid: 150 x 150 x 200 cells @ 0.5 mm -> 7.5 cm x 7.5 cm x 10 cm
grid = UniformGrid(
    shape=(150, 150, 200),
    resolution=0.5e-3,  # 0.5 mm (10 cells/wavelength at 300 kHz in water)
)

# Water propagation medium (c = 1500 m/s, rho = 1000 kg/m^3)
solver = FDTDSolver(grid=grid, c=1500.0, rho=1000.0)

# Define PZT-5 piezoelectric ceramic disc (10 mm diameter, 2 mm thick)
pzt_disc = Cylinder(
    p1=(0.0375, 0.0375, 0.018),
    p2=(0.0375, 0.0375, 0.020),
    radius=0.005,
)
pzt5_material = SimpleMaterial(
    name="pzt5",
    _rho=7750.0,  # kg/m^3
    _c=4350.0,    # m/s longitudinal wave speed
)
pzt_id = solver.register_material(pzt5_material)
solver.set_material_region(pzt_disc.voxelize(grid), pzt_id)

# Sound is faster in the ceramic, so it shortens the timestep. Add boundaries after it.
solver.add_boundary(PML(depth=12))

# Narrowband 300 kHz ultrasonic tone-burst waveform on the front face of the disc
frequency = 300e3  # 300 kHz
drive_waveform = GaussianPulse(
    position=(0, 0, 0),
    frequency=frequency,
    bandwidth=0.3 * frequency,
    amplitude=1.0e4,  # 10 kPa peak surface pressure
)
transducer_aperture = CircularMembraneSource(
    center=(0.0375, 0.0375, 0.02025),
    radius=0.005,
    normal_axis="z",
    waveform=drive_waveform,
    mode=(0, 1),
)
solver.add_source(transducer_aperture)

# Axial probes along the beam axis
solver.add_probe("axial_10mm", position=(0.0375, 0.0375, 0.030))
solver.add_probe("axial_20mm", position=(0.0375, 0.0375, 0.040))
solver.add_probe("axial_30mm", position=(0.0375, 0.0375, 0.050))
solver.add_probe("axial_40mm", position=(0.0375, 0.0375, 0.060))
solver.add_probe("axial_50mm", position=(0.0375, 0.0375, 0.070))

# Off-axis probe at z = 50 mm to compare beam directivity
solver.add_probe("off_axis_15mm", position=(0.0525, 0.0375, 0.050))

duration = 5e-5  # 50 microseconds (~75 mm travel in water)
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")
print(f"Transducer frequency: {frequency / 1e3:.0f} kHz")
print(f"Wavelength in water: {solver.c / frequency * 1e3:.2f} mm")

solver.run(duration=duration, output_file="results.h5")

on_axis_peak = float(np.max(np.abs(solver.get_probe_data("axial_30mm")["axial_30mm"])))
off_axis_peak = float(np.max(np.abs(solver.get_probe_data("off_axis_15mm")["off_axis_15mm"])))
print(f"Peak pressure @ 30 mm on-axis: {on_axis_peak:.1f} Pa, 15 mm off-axis: {off_axis_peak:.1f} Pa")
