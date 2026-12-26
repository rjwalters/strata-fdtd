"""
Doppler Effect Demonstration
============================

This example demonstrates the acoustic Doppler frequency shift for a source
moving at Mach 0.15 (50 m/s) through air using strata_fdtd v0.2:
- Direct time-stepping with FDTDSolver.step() and HDF5ResultWriter
- Continuous 5 kHz sinusoidal emitter translating along the x-axis
- Stationary upstream ("behind") and downstream ("ahead") observer probes
- FFT spectral comparison against the analytical Doppler shift formula
"""

import numpy as np

from strata_fdtd import FDTDSolver, PML, UniformGrid
from strata_fdtd.io import HDF5ResultWriter

# Uniform grid: 150 x 100 x 100 cells @ 1 mm -> 15 cm x 10 cm x 10 cm
grid = UniformGrid(
    shape=(150, 100, 100),
    resolution=1e-3,  # 1 mm
)

solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))

# Source translates along x at 50 m/s (Mach ~0.146) from x = 35 mm to x = 115 mm
source_velocity = 50.0  # m/s
f0 = 5e3                # 5 kHz rest frequency
amplitude = 1000.0      # Pa injection scale
start_x = 0.035
end_x = 0.115
center_y = 0.050
center_z = 0.050
motion_duration = (end_x - start_x) / source_velocity  # 1.6 ms

# Stationary observer probes behind, at midpoint, ahead, and off-axis
solver.add_probe("behind", position=(0.020, 0.050, 0.050))
solver.add_probe("midpoint", position=(0.075, 0.050, 0.050))
solver.add_probe("ahead", position=(0.130, 0.050, 0.050))
solver.add_probe("off_axis_left", position=(0.075, 0.030, 0.050))
solver.add_probe("off_axis_right", position=(0.075, 0.070, 0.050))

duration = motion_duration * 1.25  # 2.0 ms total simulation time
num_steps = int(np.ceil(duration / solver.dt))

c = solver.c
f_ahead = f0 * c / (c - source_velocity)
f_behind = f0 * c / (c + source_velocity)

print(f"Grid: {solver.grid.shape}")
print(f"Source frequency: {f0 / 1e3:.1f} kHz")
print(f"Source velocity: {source_velocity:.1f} m/s (Mach {source_velocity / c:.3f})")
print(f"Analytical frequency ahead:  {f_ahead / 1e3:.2f} kHz (+{(f_ahead - f0) / f0 * 100:.1f}%)")
print(f"Analytical frequency behind: {f_behind / 1e3:.2f} kHz ({(f_behind - f0) / f0 * 100:.1f}%)")
print(f"Timestep: {solver.dt:.2e} s ({num_steps} steps)")

iy = int(round(center_y / solver.dx))
iz = int(round(center_z / solver.dx))

with HDF5ResultWriter("results.h5", solver) as writer:
    for step in range(num_steps):
        t = solver.time
        if t <= motion_duration:
            x_now = start_x + source_velocity * t
            # Smooth raised-cosine ramp at start/stop to avoid impulsive clicks
            env = float(np.sin(np.pi * min(1.0, t / 1e-4)) ** 2) if t < 1e-4 else 1.0
            ix = int(np.clip(round(x_now / solver.dx), 10, solver.shape[0] - 11))
            solver.p[ix, iy, iz] += np.float32(amplitude * env * np.sin(2.0 * np.pi * f0 * t))
        solver.step()
        writer.write_timestep(step)

freqs_ahead, mag_ahead = solver.get_frequency_response("ahead", n_fft=16384)
freqs_behind, mag_behind = solver.get_frequency_response("behind", n_fft=16384)
band_a = (freqs_ahead > 2e3) & (freqs_ahead < 10e3)
band_b = (freqs_behind > 2e3) & (freqs_behind < 10e3)
peak_f_ahead = float(freqs_ahead[band_a][np.argmax(mag_ahead[band_a])])
peak_f_behind = float(freqs_behind[band_b][np.argmax(mag_behind[band_b])])
print(f"Measured dominant frequency ahead:  {peak_f_ahead / 1e3:.2f} kHz")
print(f"Measured dominant frequency behind: {peak_f_behind / 1e3:.2f} kHz")
