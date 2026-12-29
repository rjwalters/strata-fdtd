"""
Example: Scattering from a Dielectric Cylinder (2D electromagnetic FDTD)
=============================================================================
A plane wave meets an infinite cylinder of eps_r = 4 broadside. The wave is a
total-field/scattered-field source: the grid holds the total field inside a box
around the cylinder and the scattered field alone outside it, so probes outside
the box read the scattering directly. A second run of the empty grid gives the
incident field on the axis, which the scattered field is divided by.

The result is compared with the analytic series for both polarisations, TM
(E along the cylinder's axis) and TE (H along it), at two grid spacings.

Expected runtime: ~10 seconds
Output: printed comparison table

Grid: 48 x 48 and 96 x 96 cells (16 and 32 cells per wavelength at 10 GHz)
Source: plane wave along +x, 10 GHz Gaussian-modulated pulse
Cylinder: eps_r = 4, radius wavelength / pi = 9.5 mm (ka = 2)
Probes: 12 on a circle of radius 0.75 wavelengths, outside the box
"""

import numpy as np

from strata_fdtd.em import (
    C_0,
    EMPML,
    Dielectric,
    EMFDTDSolver,
    GaussianPulse,
    PlaneWave,
    cylinder_scattering,
)

frequency = 10e9  # Hz
wavelength = C_0 / frequency
radius = wavelength / np.pi
glass = Dielectric("cylinder, eps_r = 4", eps_r=4.0)
angles = 2 * np.pi * np.arange(12) / 12


def scattered_field(polarization, cells_per_wavelength):
    """Scattered axial field at the probes over the incident field on the axis.

    Returns ``(measured, analytic)`` phasors at ``frequency``.
    """
    tm = polarization == "TM"
    dx = wavelength / cells_per_wavelength
    pml = cells_per_wavelength // 2
    n = 2 * cells_per_wavelength + 2 * pml
    offset = 0.0 if tm else 0.5  # E_z sits on the grid nodes, H_z at cell centres
    centre = (n // 2 + offset) * dx
    box = (centre - 0.5 * wavelength, centre + 0.5 * wavelength)
    ring = centre + 0.75 * wavelength * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    points = (np.rint(ring / dx - offset) + offset) * dx

    def run(cylinder, positions):
        solver = EMFDTDSolver(shape=(n, n, 1), resolution=dx)
        solver.add_boundary(EMPML(depth=pml))
        solver.add_source(
            PlaneWave(
                "z" if tm else "y",
                "+x",
                (box, box),
                GaussianPulse(frequency, bandwidth=frequency),
            )
        )
        if cylinder:
            # One mask serves every component, so it is sampled at the mean
            # position of the E components: the node for E_z, E_x and E_y for TE.
            at = (np.arange(n) + (0.0 if tm else 0.25)) * dx
            distance = np.hypot(*np.meshgrid(at - centre, at - centre, indexing="ij"))
            solver.set_material(glass, (distance < radius)[:, :, None])
        probes = [solver.add_probe(str(i), position) for i, position in enumerate(positions)]
        solver.run(duration=14 / frequency)
        phasors = []
        for probe in probes:
            samples = probe.E[:, 2] if tm else probe.H[:, 2]
            times = probe.t if tm else probe.t - solver.dt / 2  # H is half a step behind
            phasors.append(np.sum(samples * np.exp(-2j * np.pi * frequency * times)))
        return np.array(phasors)

    incident = run(False, [(centre, centre)])
    with np.errstate(divide="ignore", invalid="ignore"):
        measured = run(True, points) / incident
    x, y = (points - centre).T
    analytic = cylinder_scattering(
        2 * np.pi * frequency / C_0,
        radius,
        np.sqrt(glass.eps_r),
        np.hypot(x, y),
        np.arctan2(y, x),
        polarization,
    )
    return measured, analytic


print("=" * 68)
print("EM FDTD: scattering from a dielectric cylinder (2D)")
print("=" * 68)

for polarization in ("TM", "TE"):
    results = [scattered_field(polarization, cells) for cells in (16, 32)]
    print()
    print(f"{polarization}: |scattered / incident| at {frequency / 1e9:.0f} GHz")
    print(f"{'angle':>6}{'16 cells':>12}{'series':>10}{'32 cells':>12}{'series':>10}")
    for i in range(0, len(angles), 2):
        row = "".join(
            f"{abs(measured[i]):>12.4f}{abs(analytic[i]):>10.4f}" for measured, analytic in results
        )
        print(f"{np.degrees(angles[i]):>6.0f}{row}")
    errors = [
        np.linalg.norm(measured - analytic) / np.linalg.norm(analytic)
        for measured, analytic in results
    ]
    print(f"Relative L2 error (complex field): {errors[0]:.3f} -> {errors[1]:.3f}")

print()
print("0 degrees is forward scattering. The series is evaluated where each grid")
print("has its probes, so its columns differ slightly between the two spacings.")
