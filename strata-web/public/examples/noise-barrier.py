"""
Noise Barrier Insertion Loss
=============================

Learning objectives
-------------------
- Model a thin rigid screen with SDF geometry (Box + Difference) and measure the
  insertion loss it gives a point source and a receiver in its shadow
- Separate the physics from the source spectrum by ratioing two runs: the same
  scene with and without the barrier (a transfer-function measurement)
- Connect the result to the Fresnel number N = 2 * (path difference) / wavelength,
  the parameter that barrier design formulas are written in

When to use this technique
--------------------------
Use the with/without-barrier ratio whenever the quantity of interest is a change
caused by an object (a barrier, a baffle, a shielding panel): the source spectrum
and the 1/r spreading cancel, so a broadband pulse gives the whole insertion-loss
curve in one pair of runs. Use barrier attenuation estimates early in a design,
where a quick N-based number tells you how high a wall must be before you spend
compute on a full simulation.

Builds on
---------
- basic-pulse.py: point source, PML and a downstream probe
- resonant-cavity.py: SDF geometry made with Box and Difference

How to read the output
----------------------
The table lists the insertion loss IL(f) = 20*log10(|P_free|/|P_barrier|) in
narrow bands around 3-6 kHz for three barrier heights, next to the semi-empirical
Kurze-Anderson estimate IL = 20*log10(sqrt(2*pi*N)/tanh(sqrt(2*pi*N))) + 5 dB.
Expect the loss to grow with height and with frequency (both raise N), and to
agree with the formula to within about 2 dB. The arrival time of the diffracted
pulse should match the source-to-edge-to-receiver path length, the only route
left open once the direct path is blocked.

References
----------
- Kurze, G. J. and Anderson, G. S., "Sound attenuation by barriers", Applied
  Acoustics 4(1), 35-53 (1971)
- Maekawa, Z., "Noise reduction by screens", Applied Acoustics 1(3), 157-173 (1968)

Estimated runtime: ~6 seconds (native backend)
"""

import numpy as np

from strata_fdtd import Box, Difference, FDTDSolver, GaussianPulse, PML, UniformGrid

# 30 cm x 16 cm x 16 cm free field at 2 mm resolution (17 cells per wavelength at 10 kHz)
grid = UniformGrid(
    shape=(150, 80, 80),
    resolution=2e-3,  # 2 mm
)

c = 343.0
source_pos = (0.05, 0.08, 0.03)
receiver_pos = (0.25, 0.08, 0.03)
barrier_x = 0.15  # halfway between source and receiver
probe_frequencies = [3e3, 4e3, 5e3, 6e3]
bandwidth = 8e3  # keeps the 3-6 kHz bands well above the PML residue


def run_case(barrier_top: float | None) -> np.ndarray:
    """Return the receiver trace with the barrier raised to ``barrier_top`` (None: no barrier)."""
    solver = FDTDSolver(grid=grid)
    domain = Box(min_corner=(0.0, 0.0, 0.0), max_corner=(0.30, 0.16, 0.16))
    solids = []
    if barrier_top is not None:
        # 4 mm thick screen spanning the full width, running up from the bottom of the
        # grid: a semi-infinite thin barrier, the geometry the design formula assumes
        solids.append(
            Box(
                min_corner=(barrier_x - 0.002, 0.0, 0.0),
                max_corner=(barrier_x + 0.002, 0.16, barrier_top),
            )
        )
    solver.set_geometry(Difference(domain, *solids))
    solver.add_boundary(PML(depth=10))
    solver.add_source(
        GaussianPulse(position=source_pos, frequency=5e3, bandwidth=bandwidth, amplitude=1000.0)
    )
    solver.add_probe("receiver", position=receiver_pos)
    solver.run(duration=1.6e-3)  # 1.6 ms (~55 cm of travel)
    return solver.get_probe_data("receiver")["receiver"].copy()


def kurze_anderson(fresnel_number: float) -> float:
    """Barrier attenuation in dB for a thin infinite screen, N = 2 * path difference / lambda."""
    x = np.sqrt(2.0 * np.pi * fresnel_number)
    return 20.0 * np.log10(x / np.tanh(x)) + 5.0


def band_power(spectrum: np.ndarray, freqs: np.ndarray, center: float) -> np.float64:
    """Mean spectral power within +/-6% of ``center``."""
    band = (freqs > 0.94 * center) & (freqs < 1.06 * center)
    return np.mean(spectrum[band] ** 2)


free_field = run_case(None)
dt = FDTDSolver(grid=grid).dt
n_fft = 4096
freqs = np.fft.rfftfreq(n_fft, dt)
free_spectrum = np.abs(np.fft.rfft(free_field, n_fft))

pulse_delay = 4.0 / (np.pi * bandwidth)  # GaussianPulse peaks 4 sigma after t = 0
edge_distance = barrier_x - source_pos[0]  # source and receiver are both 10 cm from the screen
print(f"Grid: {grid.shape} @ {grid.resolution * 1e3:.0f} mm")
print(f"Source/receiver distance to the barrier: {edge_distance * 1e2:.1f} cm each")
print(f"Timestep: {dt:.2e} s ({int(np.ceil(1.6e-3 / dt))} steps per run)")
print()
print("Barrier top   Freq    N      IL (dB)   Kurze-Anderson (dB)")
tallest_trace = None
for height_above_line in (0.02, 0.05, 0.08):
    barrier_top = source_pos[2] + height_above_line
    trace = run_case(barrier_top)
    spectrum = np.abs(np.fft.rfft(trace, n_fft))
    tallest_trace = trace
    for f in probe_frequencies:
        path_difference = 2.0 * np.hypot(edge_distance, height_above_line) - 2.0 * edge_distance
        fresnel = 2.0 * path_difference / (c / f)
        il = 10.0 * np.log10(band_power(free_spectrum, freqs, f) / band_power(spectrum, freqs, f))
        print(
            f"{barrier_top * 1e2:8.1f} cm  {f / 1e3:4.0f} kHz  {fresnel:5.2f}  "
            f"{il:9.1f}   {kurze_anderson(fresnel):10.1f}"
        )
    print()

# The direct path is blocked, so the strongest arrival must be the pulse that
# travelled source -> edge -> receiver
arrival = float(np.argmax(np.abs(tallest_trace)) * dt)
diffracted_path = 2.0 * np.hypot(edge_distance, 0.08)
print(f"Tallest barrier: peak arrival at {arrival * 1e3:.3f} ms "
      f"(edge path predicts {(diffracted_path / c + pulse_delay) * 1e3:.3f} ms)")
