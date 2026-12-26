#!/usr/bin/env python3
"""
Example: Response of a sealed and a ported loudspeaker
======================================================

The same woofer in the same 10 litre cabinet, once sealed and once with a port.
The driver is described by its data-sheet (Thiele-Small) values and is coupled
both ways to the air, so the box resonance, the port tuning and the cabinet's
effect on the sound around it all come out of the simulation.

Prints, for 2.83 V at the terminals:
- level at 1 m in front, to the side and behind (free space)
- electrical impedance, whose two peaks and the dip between them show the port tuning
- cone movement

Runtime: under a minute at the default 10 mm grid. Good up to about 2 kHz there;
halving the grid doubles that and takes about 16 times as long.

Usage:
    python examples/loudspeaker_response.py
    python examples/loudspeaker_response.py --plot response.png
"""

import argparse

import numpy as np

from strata_fdtd import PML, DriverParameters, FDTDSolver, gaussian_voltage

WOOFER = DriverParameters.from_thiele_small(
    fs=45, Qes=0.40, Qms=5.0, Vas=0.018, Sd=0.0133, Re=6.0, Le=0.4e-3
)
INNER = (0.20, 0.20, 0.25)   # width, depth, height in meters: 10 litres
WALL = 0.02
PORT = (0.06, 0.04, 0.14)    # width, height, length in meters
PML_CELLS = 8


def simulate(ported: bool, frequencies, resolution: float, duration: float):
    """Return (solver, driver, far-field surface, driver position)."""
    dx = resolution
    gap = PML_CELLS + 6                                     # cells of air and PML round the box
    wall = max(1, round(WALL / dx))
    inner = [round(s / dx) for s in INNER]
    shape = tuple(n + 2 * (wall + gap) for n in inner)

    air = np.ones(shape, dtype=bool)
    air[tuple(slice(gap, gap + n + 2 * wall) for n in inner)] = False
    air[tuple(slice(gap + wall, gap + wall + n) for n in inner)] = True
    middle = shape[0] // 2
    front, floor = gap, gap + wall                          # the baffle faces -y
    if ported:
        w, h, length = (round(s / dx) for s in PORT)
        x0, z0 = middle - w // 2, floor + 2
        y = slice(front, front + length)
        air[x0 - 1:x0 + w + 1, y, z0 - 1:z0 + h + 1] = False    # tube, one cell thick
        air[x0:x0 + w, y, z0:z0 + h] = True

    solver = FDTDSolver(shape=shape, resolution=dx)
    solver.set_geometry(air)
    solver.add_boundary(PML(depth=PML_CELLS))
    position = (shape[0] * dx / 2, (front + wall / 2) * dx, (floor + 0.66 * inner[2]) * dx)
    driver = solver.add_driver(
        "woofer", WOOFER, position, "y", gaussian_voltage(1.5 * max(frequencies)), facing=-1
    )
    surface = solver.add_far_field_surface(PML_CELLS + 3, frequencies)
    solver.run(duration=duration)
    return solver, driver, surface, position


def analyse(driver, surface, position, frequencies):
    """Level at 1 m (dB), impedance (ohm) and peak cone movement (mm) for 2.83 V."""
    x, y, z = position
    spots = [(x, y - 1, z), (x + 1, y, z), (x, y + 1, z)]
    drive = driver.spectrum("voltage", frequencies)
    pascal = surface.pressure(spots) / drive[:, None] * 2.83
    level = 20 * np.log10(np.abs(pascal) / 20e-6)
    travel = np.abs(driver.spectrum("displacement", frequencies) / drive) * 2.83 * np.sqrt(2) * 1e3
    return level, driver.impedance(frequencies), travel


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--resolution", type=float, default=0.01, help="grid spacing in meters")
    parser.add_argument("--duration", type=float, default=0.25, help="simulated time in seconds")
    parser.add_argument("--plot", help="write a figure to this file (needs matplotlib)")
    args = parser.parse_args()

    frequencies = np.geomspace(25, 1500, 48)
    results = {}
    for name, ported in (("sealed", False), ("ported", True)):
        solver, driver, surface, position = simulate(ported, frequencies, args.resolution, args.duration)
        results[name] = analyse(driver, surface, position, frequencies)
        x = np.abs(driver.record()["displacement"])
        left = x[-len(x) // 50:].max() / x.max()
        print(f"{name}: {solver.step_count} steps, movement left at the end {left:.1e} of the peak")
        if left > 0.01:
            print("  still ringing: use a longer --duration for trustworthy low frequencies")

    print(f"\n{'':>6} | {'sealed':^40} | {'ported':^40}")
    head = f"{'front':>7}{'side':>7}{'rear dB':>9}{'ohm':>7}{'mm':>7}   "
    print(f"{'Hz':>6} | {head} | {head}")
    for k in range(0, len(frequencies), 2):
        row = f"{frequencies[k]:6.0f}"
        for level, z, travel in results.values():
            row += f" | {level[k, 0]:7.1f}{level[k, 1]:7.1f}{level[k, 2]:9.1f}{abs(z[k]):7.1f}{travel[k]:7.2f}   "
        print(row)

    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, layout="constrained")
        for (name, (level, z, travel)), color in zip(results.items(), ("#2563eb", "#d97706"), strict=True):
            axes[0].semilogx(frequencies, level[:, 0], color=color, label=f"{name}, front")
            axes[0].semilogx(frequencies, level[:, 2], color=color, ls=":", label=f"{name}, rear")
            axes[1].semilogx(frequencies, np.abs(z), color=color, label=name)
            axes[2].semilogx(frequencies, travel, color=color, label=name)
        labels = ("Level at 1 m, 2.83 V (dB SPL)", "Impedance (ohm)", "Cone movement, peak (mm)")
        for ax, label in zip(axes, labels, strict=True):
            ax.set_ylabel(label)
            ax.grid(alpha=0.3, which="both")
            ax.legend()
        axes[2].set_xlabel("Frequency (Hz)")
        fig.savefig(args.plot, dpi=130)
        print(f"\nFigure: {args.plot}")


if __name__ == "__main__":
    main()
