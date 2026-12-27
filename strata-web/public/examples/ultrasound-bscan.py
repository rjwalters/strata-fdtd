"""
Ultrasound B-Scan of a Phantom
==============================

Learning objectives
-------------------
- Assemble an image from many short simulations: one FDTDSolver run per
  transducer position, each recording a pulse-echo A-line
- Convert round-trip time to depth with a calibration echo, take the analytic
  signal (Hilbert envelope) and log-compress it into a B-mode image
- Recognise the imaging signatures of a rigid, stone-like inclusion: a bright
  arc where the line of sight meets its front surface, no echoes from inside it,
  and a lateral echo width set by diffraction rather than by the beam

When to use this technique
--------------------------
Repeated runs are the tool whenever the measurement is a scan: B-scans, tomography,
arrays that fire element by element, or parameter sweeps that share a grid. Keep
the grid and phantom fixed and move only the source and probe, so that every
A-line shares the same numerical time axis. Use a reference reflector of known
depth (here the tank's back wall) to calibrate time to depth: the discrete grid
disperses the pulse slightly, so the nominal sound speed is a few percent off.

Builds on
---------
- pzt-transducer.py: a pulse-echo setup in water and a probe on the source
- phased-array.py: many source positions in one domain

How to read the output
----------------------
The character map shows echo strength (blank is weakest) against depth (rows)
and transducer position (columns). The bright arc is the sphere's front surface:
with a point source and receiver at the same place the echo comes from the
surface point on the line of sight to the sphere's centre, so the arc's depth
follows sqrt(offset^2 + standoff^2) - radius and barely curves: 19 mm on the
centre line and 19.3 mm at +/-4 mm. The arc is a little wider than the 12 mm
sphere because the edges diffract. The sphere is opaque: the strongest echo from
its lower half and the water just behind it is roughly 20 dB below the front echo.
The bright line at 44.8 mm is the tank's back wall; at 1.6 wavelengths the
sphere is too small to cast a clean acoustic shadow, so diffraction keeps that
line fairly continuous behind it.

References
----------
- Szabo, T. L., "Diagnostic Ultrasound Imaging: Inside Out", 2nd ed. (2013), ch. 1
- Jensen, J. A., "Estimation of blood velocities using ultrasound",
  Cambridge University Press (1996), ch. 1 (the pulse-echo equation)

Estimated runtime: ~12 seconds (native backend)
"""

import numpy as np
from scipy.signal import hilbert

from strata_fdtd import Box, Difference, FDTDSolver, GaussianPulse, PML, Sphere, UniformGrid

# 30 mm x 20 mm x 44.8 mm water tank at 0.4 mm resolution (19 cells per wavelength)
grid = UniformGrid(
    shape=(75, 50, 112),
    resolution=0.4e-3,  # 0.4 mm
)
c_water = 1500.0
frequency = 200e3  # 200 kHz: 7.5 mm wavelength in water
bandwidth = 200e3
transducer_z = 3 * 0.4e-3  # 1.2 mm below the rigid top face
sphere_center = (0.015, 0.010, 0.025)
sphere_radius = 0.006
n_lines = 17
pitch = 0.8e-3  # lateral step between A-lines

domain = Box(min_corner=(0.0, 0.0, 0.0), max_corner=(0.030, 0.020, 0.0448))
phantom = Difference(domain, Sphere(center=sphere_center, radius=sphere_radius))
scan_x = sphere_center[0] + (np.arange(n_lines) - (n_lines - 1) / 2) * pitch


def a_line(x: float) -> np.ndarray:
    """Pulse-echo trace: the transducer fires a pulse and listens at the same cell."""
    solver = FDTDSolver(grid=grid, c=c_water, rho=1000.0)
    solver.set_geometry(phantom)  # the sphere is rigid; top and bottom faces are rigid too
    solver.add_boundary(PML(depth=8, axis=("x", "y")))
    position = (float(x), sphere_center[1], transducer_z)
    solver.add_source(GaussianPulse(position=position, frequency=frequency, bandwidth=bandwidth))
    solver.add_probe("echo", position=position)
    # 80 us: long enough for the Hilbert envelope of the back-wall echo (about 68 us) to be
    # free of end effects, short enough to exclude the echo's second bounce off the top face
    solver.run(duration=80e-6)
    return solver.get_probe_data("echo")["echo"].copy()


dt = FDTDSolver(grid=grid, c=c_water).dt
envelope = np.array([np.abs(hilbert(a_line(x))) for x in scan_x])
time_axis = np.arange(envelope.shape[1]) * dt
envelope[:, time_axis > 74e-6] = 0.0  # ignore the late reverberation of the tank

# Depth calibration from the back-wall echo on the outermost line, clear of the sphere.
# The tank's far wall is the last and strongest reflector, so look for it in the last
# third of the record (the reverberation after it has already been zeroed above)
back_wall = 0.0448
pulse_delay = 4.0 / (np.pi * bandwidth)  # GaussianPulse peaks 4 sigma after t = 0
window = time_axis > time_axis[-1] * 2.0 / 3.0
round_trip = time_axis[window][np.argmax(envelope[0, window])] - pulse_delay
effective_speed = 2.0 * (back_wall - transducer_z) / round_trip
depth = np.maximum(time_axis - pulse_delay, 0.0) * effective_speed / 2.0 + transducer_z

print(f"Grid: {grid.shape} @ {grid.resolution * 1e3:.1f} mm, {n_lines} A-lines at {pitch * 1e3:.1f} mm pitch")
print(f"Frequency: {frequency / 1e3:.0f} kHz ({c_water / frequency / grid.resolution:.0f} cells per wavelength)")
print(f"Back-wall echo at {(round_trip + pulse_delay) * 1e6:.1f} us -> effective sound speed {effective_speed:.0f} m/s "
      f"({(effective_speed / c_water - 1.0) * 100.0:+.1f}% versus {c_water:.0f} m/s)")

# Like a real scanner, blank the transducer while it transmits: everything above 10 mm depth
# is the outgoing pulse and its reverberation in the near field of the top face
envelope[:, depth < 0.010] = 0.0
print()

# B-mode image: 1.6 mm depth rows, one column per A-line, 40 dB dynamic range
row_m = 1.6e-3
rows = np.arange(row_m, back_wall, row_m)
row_of_sample = np.floor((depth - row_m) / row_m).astype(int)
in_image = (row_of_sample >= 0) & (row_of_sample < len(rows))
image_db = np.full((len(rows), n_lines), -np.inf)
np.maximum.at(
    image_db,
    (row_of_sample[in_image], np.broadcast_to(np.arange(n_lines)[:, None], (n_lines, int(in_image.sum())))),
    20.0 * np.log10(envelope[:, in_image] + 1e-12),
)
image_db = np.nan_to_num(image_db - image_db.max(), nan=-40.0)
shade = " .:-=+*#%@"
print("B-mode image (top row = 1.6 mm depth, one character per A-line):")
for z, row in zip(rows, image_db, strict=True):
    level = np.clip(((row + 40.0) / 40.0 * (len(shade) - 1)).astype(int), 0, len(shade) - 1)
    print(f"{z * 1e3:5.1f} mm " + "".join(shade[i] for i in level))
print()


def strongest_echo(line: int, shallow: float, deep: float) -> tuple[float, float]:
    """Depth and amplitude of the strongest echo on one A-line between two depths."""
    gated = np.where((depth > shallow) & (depth < deep), envelope[line], 0.0)
    i = int(np.argmax(gated))
    return depth[i], envelope[line, i]


# Front surface of the sphere: strongest echo between the transducer and its centre
center = n_lines // 2
front = [strongest_echo(line, 0.014, sphere_center[2]) for line in range(n_lines)]
front_depth = np.array([d for d, _ in front])
front_level_db = 20.0 * np.log10(np.array([a for _, a in front]) / front[center][1])
standoff = sphere_center[2] - transducer_z  # transducer to sphere centre, straight down

print("Front-surface echo depth (mm):   measured   monostatic geometry")
for line in (center, center - 5, center + 5):
    offset = scan_x[line] - sphere_center[0]
    # The echo comes from the surface point on the line of sight to the sphere's centre
    expected_depth = transducer_z + np.hypot(offset, standoff) - sphere_radius
    print(f"  line {line:2d} (offset {offset * 1e3:+4.1f} mm):   {front_depth[line] * 1e3:6.1f}     "
          f"{expected_depth * 1e3:9.1f}")

bright = np.count_nonzero(front_level_db > -6.0)
print(f"Arc width within 6 dB of its peak: {bright} lines = {bright * pitch * 1e3:.1f} mm "
      f"(sphere diameter {2 * sphere_radius * 1e3:.0f} mm)")

_, inside_level = strongest_echo(center, sphere_center[2], sphere_center[2] + sphere_radius + 2e-3)
inside_db = 20.0 * np.log10(inside_level / front[center][1])
print(f"Strongest echo from the sphere's lower half and just behind it: {inside_db:.0f} dB "
      "relative to its front echo (an opaque, stone-like inclusion)")
