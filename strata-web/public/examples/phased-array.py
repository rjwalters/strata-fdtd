"""
Phased Array Beam Steering
==========================

This example demonstrates electronic ultrasound beam steering in strata_fdtd v0.2:
- 16-element linear transducer array in water
- Per-element electronic time delays using DelayedWaveform
- CircularMembraneSource aperture elements focused at 4.5 cm, +20 degrees
- Angular fan of probes at the focal distance measuring the beam direction
"""

import numpy as np

from strata_fdtd import (
    CircularMembraneSource,
    DelayedWaveform,
    FDTDSolver,
    GaussianPulse,
    PML,
    UniformGrid,
)

# Uniform grid: 200 x 150 x 200 cells @ 0.5 mm -> 10 cm x 7.5 cm x 10 cm
grid = UniformGrid(
    shape=(200, 150, 200),
    resolution=0.5e-3,  # 0.5 mm
)

# Water medium (c = 1500 m/s, rho = 1000 kg/m^3)
c_water = 1500.0
solver = FDTDSolver(grid=grid, c=c_water, rho=1000.0)
solver.add_boundary(PML(depth=12))

# 16-element linear array at 300 kHz (lambda = 5.0 mm = 10 cells, half-wavelength pitch = 2.5 mm)
n_elements = 16
element_pitch = 2.5e-3  # 2.5 mm (lambda / 2 -> avoids grating lobes)
frequency = 300e3       # 300 kHz
wavelength = c_water / frequency
steering_angle_deg = 20.0
steering_angle = np.deg2rad(steering_angle_deg)

# The probes sit inside the 40 mm array's near field (up to about 80 mm), so steering
# alone gives no single beam there. Focus on the target: the nearest element fires last.
focal_distance = 0.045
element_offsets = (np.arange(n_elements) - (n_elements - 1) / 2.0) * element_pitch
target_x = focal_distance * np.sin(steering_angle)
target_z = focal_distance * np.cos(steering_angle)
path_lengths = np.hypot(target_x - element_offsets, target_z)
delays = (path_lengths.max() - path_lengths) / c_water

base_waveform = GaussianPulse(
    position=(0, 0, 0),
    frequency=frequency,
    bandwidth=0.35 * frequency,
    amplitude=5000.0,
)

array_center = np.array([0.050, 0.0375, 0.02025])
for n in range(n_elements):
    elem_center = (
        float(array_center[0] + element_offsets[n]),
        float(array_center[1]),
        float(array_center[2]),
    )
    delayed_wf = DelayedWaveform(
        source=base_waveform,
        delay_seconds=float(delays[n]),
    )
    solver.add_source(
        CircularMembraneSource(
            center=elem_center,
            radius=0.001,
            normal_axis="z",
            waveform=delayed_wf,
        )
    )

# Angular probe arc at 4.5 cm range (-30 deg to +30 deg)
angles_deg = [-30, -20, -10, 0, 10, 20, 30]
for deg in angles_deg:
    rad = np.deg2rad(deg)
    px = float(array_center[0] + focal_distance * np.sin(rad))
    pz = float(array_center[2] + focal_distance * np.cos(rad))
    solver.add_probe(f"arc_{deg:+d}deg", position=(px, float(array_center[1]), pz))

duration = 6e-5  # 60 microseconds (90 mm travel in water)
num_steps = int(np.ceil(duration / solver.dt))

print(f"Grid: {solver.grid.shape}")
print(f"Array: {n_elements} elements, pitch = {element_pitch * 1e3:.2f} mm")
print(f"Frequency: {frequency / 1e3:.0f} kHz (wavelength: {wavelength * 1e3:.2f} mm)")
print(f"Target steering angle: +{steering_angle_deg:.1f} deg (max delay: {delays.max() * 1e6:.2f} us)")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")

solver.run(duration=duration, output_file="results.h5")

peaks = {
    deg: float(np.max(np.abs(solver.get_probe_data(f"arc_{deg:+d}deg")[f"arc_{deg:+d}deg"])))
    for deg in angles_deg
}
best_deg = max(peaks, key=lambda d: peaks[d])
print(f"Measured peak beam direction on 4.5 cm arc: {best_deg:+d} deg ({peaks[best_deg]:.1f} Pa)")
