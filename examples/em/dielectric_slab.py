"""
Example: Fresnel Coefficients of a Dielectric Slab (1D electromagnetic FDTD)
=============================================================================
A 10 GHz pulse from a current sheet meets a slab of eps_r = 4 one wavelength
thick (in the slab). The reflection and transmission spectra come from two
runs of the same pulse, with and without the slab: the difference at a probe
before the slab is the reflected wave, the field at a probe behind it the
transmitted wave, and the ratios to the reference run are r(w) and t(w).
They are compared with Fresnel's coefficients for one interface and with the
Airy formula that sums the two interfaces of the slab.

Expected runtime: ~10 seconds
Output: printed comparison table

Grid: 1200 cells @ 0.75 mm (40 cells per wavelength at 10 GHz in vacuum)
Source: 10 GHz Gaussian-modulated pulse on a sheet at 15 mm
Slab: eps_r = 4, 15 mm thick, starting at 450 mm
Probes: 375 mm (before the slab) and 675 mm (behind it)
"""

import numpy as np

from strata_fdtd.em import C_0, EMPML, CurrentSheet, Dielectric, EMFDTDSolver, GaussianPulse
from strata_fdtd.em.analytic import fresnel_coefficients, measure_slab, slab_coefficients

frequency = 10e9  # Hz
cells_per_wavelength = 40
dx = C_0 / frequency / cells_per_wavelength
n = 30 * cells_per_wavelength
front = 20 * cells_per_wavelength
thickness = 20
slab = Dielectric("slab, eps_r = 4", eps_r=4.0)
x_before, x_after = (front - 5 * cells_per_wavelength) * dx, (
    front + thickness + 5 * cells_per_wavelength
) * dx


def run(material=None):
    """One pulse with (``material``) or without the slab; returns the two probes."""
    solver = EMFDTDSolver(shape=(n, 1, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    solver.add_source(
        CurrentSheet("z", "x", 20 * dx, GaussianPulse(frequency, bandwidth=frequency))
    )
    probes = [solver.add_probe("before", (x_before,)), solver.add_probe("after", (x_after,))]
    if material is not None:
        mask = np.zeros(solver.shape, bool)
        mask[front : front + thickness] = True
        solver.set_material(material, mask)
    solver.run(duration=1.5 * 30 / frequency)
    return solver, probes


print("=" * 68)
print("EM FDTD: Fresnel coefficients of a dielectric slab (1D)")
print("=" * 68)
print(
    f"Grid: {n} cells @ {dx * 1e3:.2f} mm, slab {thickness * dx * 1e3:.1f} mm thick "
    f"({thickness / cells_per_wavelength * np.sqrt(slab.eps_r):.2f} wavelengths inside)"
)
print(
    f"Single interface, air to slab: r = {fresnel_coefficients(1.0, 2.0)[0]:+.4f}, "
    f"t = {fresnel_coefficients(1.0, 2.0)[1]:.4f}"
)
print("=" * 68)
print("Running the reference pulse and the pulse with the slab...")

_, reference = run()
solver, measured = run(slab)
freqs, r, t = measure_slab(
    solver, *measured, *reference, front=(front - 0.5) * dx, thickness=thickness * dx
)
index = np.sqrt(slab.eps_r)
r_airy, t_airy = slab_coefficients(
    1.0, index, 1.0, np.exp(-1j * 2 * np.pi * freqs * index * thickness * dx / C_0)
)
band = (freqs > 0.5 * frequency) & (freqs < 1.0 * frequency)

print()
print(
    f"{'f GHz':>6}{'|r| FDTD':>12}{'|r| Airy':>12}{'arg r FDTD':>12}{'arg r Airy':>12}"
    f"{'|t| FDTD':>12}{'|t| Airy':>12}"
)
for f in range(5, 11):
    i = np.argmin(np.abs(freqs - f * 1e9))
    print(
        f"{f:>6}{abs(r[i]):>12.4f}{abs(r_airy[i]):>12.4f}{np.angle(r[i]):>12.3f}{np.angle(r_airy[i]):>12.3f}"
        f"{abs(t[i]):>12.4f}{abs(t_airy[i]):>12.4f}"
    )


def worst(measured, analytic):
    """Largest difference over the band, or nan when the record has no frequencies in it."""
    difference = np.abs(measured[band] - analytic[band])
    return difference.max() if difference.size else float("nan")


print()
print(
    "Largest error against the Airy formula from 5 to 10 GHz: "
    f"|r| {worst(np.abs(r), np.abs(r_airy)):.3f}, |t| {worst(np.abs(t), np.abs(t_airy)):.3f}"
)
power = np.abs(np.abs(r) ** 2 + np.abs(t) ** 2 - 1)
print(
    f"Power check, largest |r|^2 + |t|^2 - 1 (air on both sides): {worst(power, np.zeros_like(power)):.3f}"
)
print()
print("The reflection swings between the single-interface value and zero as the")
print("round trip through the slab goes in and out of phase; the FDTD follows the")
print("analytic curve to within the numerical dispersion of the grid.")
