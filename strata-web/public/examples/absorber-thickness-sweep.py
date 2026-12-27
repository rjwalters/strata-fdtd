"""
Parametric Study: Absorber Thickness
====================================

Learning objectives
-------------------
- Run a parameter sweep in one script: build a small solver per case, collect
  the results in a table, and let the trend answer a design question
- Measure normal-incidence absorption with an impedance tube: a plane pulse in a
  narrow tube, a rigid-backed sample, and the incident and reflected waves
  separated in time
- Validate a time-domain material model against its own frequency-domain
  formula: FDTD absorption versus the Johnson-Champoux-Allard (JCA) layer model

When to use this technique
--------------------------
A parametric study is the right tool when a single number has to meet a target:
the thinnest absorber that absorbs enough at the worst frequency, the lightest
panel, the shortest neck. Keep each case cheap, as here, where the tube is only
12 x 12 cells wide, so that dozens of cases fit in seconds. The two-window
separation of incident and reflected waves works whenever the sample is far
enough from the probe for the reflected pulse to arrive after the incident one
has passed; otherwise use the two-microphone transfer-function method
(ISO 10534-2).

Builds on
---------
- template.py: a porous material assigned to a slab
- basic-pulse.py: a plane source and a probe

How to read the output
----------------------
Each row is one layer thickness; each column a frequency. The FDTD absorption
coefficient alpha = 1 - |R|^2 should track the JCA value to within a few
hundredths, because the material's poles are fitted to that model. Expect alpha
to rise with thickness at low frequency (the layer has to be a fair fraction of
a fair fraction of a wavelength inside the porous material before it can
absorb) and to reach 0.85 or more above 1 kHz for 48 mm and more. Beyond about
50 mm the extra material only helps below 500 Hz, which is the sort of
trade-off a sweep makes visible.

References
----------
- Cox, T. J. and D'Antonio, P., "Acoustic Absorbers and Diffusers", 3rd ed.,
  CRC Press (2017), ch. 5-6
- ISO 10534-2, "Acoustics - Determination of sound absorption coefficient and
  impedance in impedance tubes - Part 2: Transfer-function method" (1998)
- Johnson, D. L., Koplik, J. and Dashen, R., "Theory of dynamic permeability and
  tortuosity in fluid-saturated porous media", J. Fluid Mech. 176, 379 (1987)

Estimated runtime: <5 seconds (native backend)
"""

from dataclasses import replace

import numpy as np

from strata_fdtd import Box, Difference, FDTDSolver, GaussianPulse, PML, UniformGrid
from strata_fdtd.materials import FIBERGLASS_48

# Impedance tube: 24 mm wide, 52 cm long, at 2 mm resolution (17 cells per wavelength at 10 kHz)
grid = UniformGrid(shape=(12, 12, 260), resolution=2e-3)
tube_shape, resolution = grid.shape, grid.resolution
backing_cells = 12  # rigid wall closing the far end
source_z = 12  # plane source just outside the absorbing layer at the near end
probe_offset = 120  # cells between the probe and the sample surface
frequency = 3e3
bandwidth = 6e3
c = 343.0
material = FIBERGLASS_48
thicknesses = [0.012, 0.024, 0.048, 0.096]  # layer thicknesses to sweep
probe_frequencies = [500.0, 1000.0, 2000.0, 4000.0]


def absorption(thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """Normal-incidence absorption coefficient spectrum of a rigid-backed layer."""
    solver = FDTDSolver(grid=grid)
    width = tube_shape[0] * resolution
    length = tube_shape[2] * resolution
    tube = Box(min_corner=(0.0, 0.0, 0.0), max_corner=(width, width, length))
    wall = Box(
        min_corner=(0.0, 0.0, length - backing_cells * resolution),
        max_corner=(width, width, length),
    )
    solver.set_geometry(Difference(tube, wall))
    sample_cells = int(round(thickness / resolution))
    front = tube_shape[2] - backing_cells - sample_cells
    solver.set_material_box(
        solver.register_material(material), (0, tube_shape[0]), (0, tube_shape[1]), (front, front + sample_cells)
    )
    solver.add_boundary(PML(depth=10, axis="z"))  # anechoic source end: no re-reflection
    solver.add_source(
        GaussianPulse(
            position={"axis": 2, "index": source_z},
            frequency=frequency,
            bandwidth=bandwidth,
            amplitude=1000.0,
            source_type="plane",
        )
    )
    probe_z = front - probe_offset
    solver.add_probe("microphone", position=(tube_shape[0] // 2, tube_shape[1] // 2, probe_z))
    solver.run(duration=4.0e-3)

    trace = solver.get_probe_data("microphone")["microphone"]
    time_axis = np.arange(len(trace)) * solver.dt
    pulse_delay = 4.0 / (np.pi * bandwidth)
    # The incident pulse passes the probe, the reflected one returns probe_offset
    # cells later: split the record halfway between the two arrivals
    split = pulse_delay + (probe_z - source_z) * resolution / c + probe_offset * resolution / c
    incident = trace * (time_axis < split)
    reflected = trace * (time_axis >= split)
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, solver.dt)
    reflection = np.abs(np.fft.rfft(reflected, n_fft)) / np.abs(np.fft.rfft(incident, n_fft))
    return freqs, 1.0 - reflection**2


dt = FDTDSolver(grid=grid).dt
steps = int(np.ceil(4.0e-3 / dt))
print(f"Tube: {tube_shape[2] * resolution * 1e2:.0f} cm x {tube_shape[0] * resolution * 1e3:.0f} mm, "
      f"grid {tube_shape} @ {resolution * 1e3:.0f} mm")
print(f"Material: {material.name} (flow resistivity {material.flow_resistivity:.0f} Pa s/m^2), "
      f"rigid backing, anechoic source end")
print(f"Timestep: {dt:.2e} s ({steps} steps per case)")
print()
print(f"{'thickness':>9s}   " + "   ".join(f"{f / 1e3:4.1f} kHz" for f in probe_frequencies))
print(f"{'':>9s}   " + "   ".join("FDTD  JCA" for _ in probe_frequencies))
for thickness in thicknesses:
    freqs, alpha = absorption(thickness)
    layer = replace(material, thickness=thickness)
    exact = layer.absorption_coefficient_layer(2.0 * np.pi * np.array(probe_frequencies), 1.204 * c)
    measured = alpha[np.argmin(np.abs(freqs[None, :] - np.array(probe_frequencies)[:, None]), axis=1)]
    print(f"{thickness * 1e3:7.0f} mm   " + "   ".join(
        f"{a:4.2f} {e:4.2f}" for a, e in zip(measured, exact, strict=True)
    ))
print("\n(FDTD = simulated, JCA = Johnson-Champoux-Allard analytical layer model)")
