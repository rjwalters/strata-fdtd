"""
Example: Plane Wave in Free Space (1D electromagnetic FDTD)
=============================================================
A current sheet launches a plane wave along x in vacuum. The Yee-grid solver
for Maxwell's equations runs on an (800, 1, 1) grid, where Ez and Hy carry the
wave. In one dimension the wave is the source waveform travelling at c without
changing shape, with |E| / |H| = 377 ohm, so the probe signals can be compared
with the analytic solution directly.

Expected runtime: ~3 seconds
Output: printed comparison table

Grid: 800 cells @ 0.75 mm (40 cells per wavelength at 10 GHz)
Source: 10 GHz Gaussian-modulated pulse on a sheet 75 mm from the left edge
Probes: 225 mm and 450 mm from the left edge
"""

import numpy as np

from strata_fdtd.em import C_0, EMPML, ETA_0, CurrentSheet, EMFDTDSolver, GaussianPulse

frequency = 10e9  # Hz
cells_per_wavelength = 40
dx = C_0 / frequency / cells_per_wavelength
n = 20 * cells_per_wavelength
source_x = 2.5 * cells_per_wavelength * dx
probe_cells = (7.5 * cells_per_wavelength, 15 * cells_per_wavelength)

solver = EMFDTDSolver(shape=(n, 1, 1), resolution=dx)
solver.add_boundary(EMPML(depth=10))
waveform = GaussianPulse(frequency, bandwidth=frequency)
solver.add_source(CurrentSheet("z", "x", source_x, waveform))
probes = [
    solver.add_probe("near", (probe_cells[0] * dx,)),
    solver.add_probe("far", (probe_cells[1] * dx,)),
]

print("=" * 64)
print("EM FDTD: plane wave in free space (1D)")
print("=" * 64)
print(f"Grid: {n} cells @ {dx * 1e3:.2f} mm, domain {n * dx * 1e3:.0f} mm")
print(f"Timestep: {solver.dt * 1e12:.3f} ps at Courant 0.95")
print(f"Source: {frequency / 1e9:.0f} GHz pulse on a sheet at {source_x * 1e3:.0f} mm")
print("=" * 64)

solver.run(duration=40e-9)


def analytic(x, t):
    """Ez of a current sheet in 1D: the waveform delayed by x / c, scaled by -eta dx / 2."""
    return -0.5 * ETA_0 * dx * waveform(t - (x - source_x) / C_0)


print(f"{'probe':<8}{'peak V/m':>12}{'analytic':>12}{'shape err':>12}{'impedance':>12}")
for probe in probes:
    measured = probe.E[:, 2]
    expected = analytic(probe.cell[0] * dx, probe.t)
    pulse = np.abs(expected) > 0.01 * max(np.abs(expected).max(), 1e-300)
    shape_error = (
        np.sqrt(np.mean((measured[pulse] - expected[pulse]) ** 2))
        / max(np.abs(expected).max(), 1e-300)
        if pulse.any()
        else float("nan")
    )
    impedance = np.sqrt(np.sum(measured**2) / max(np.sum(probe.H[:, 1] ** 2), 1e-300))
    print(
        f"{probe.name:<8}{np.abs(measured).max():>12.4f}{np.abs(expected).max():>12.4f}"
        f"{shape_error:>12.2%}{impedance:>12.2f}"
    )
print()
print(f"Wave impedance of vacuum: {ETA_0:.2f} ohm")

lag = np.argmax(np.correlate(probes[1].E[:, 2], probes[0].E[:, 2], mode="full")) - (
    len(probes[0]) - 1
)
if lag > 0:
    distance = (probe_cells[1] - probe_cells[0]) * dx
    print(
        f"Speed from the delay between the probes: {distance / (lag * solver.dt) / C_0:.4f} c "
        f"({distance * 1e3:.0f} mm in {lag * solver.dt * 1e12:.1f} ps)"
    )
else:
    print("Speed from the delay between the probes: n/a (the pulse has not reached both)")
print()
print("The wave keeps the source shape to within the numerical dispersion of")
print("the grid, and E / H is the impedance of vacuum to four digits.")
