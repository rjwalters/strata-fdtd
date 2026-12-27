"""
Room Modes and Reverberation
============================

Learning objectives
-------------------
- Build a shoebox room from a Box and RigidBoundary and read its modal
  frequencies from the FFT of an impulse response
- Place porous absorbers with MaterializedGeometry and register_material through
  set_geometry, without changing the grid
- Track the total acoustic energy with track_energy=True and turn its decay into
  a reverberation time, then compare with Sabine's formula

When to use this technique
--------------------------
Room-scale problems are modal: below the Schroeder frequency the response is
dominated by discrete modes, so a single broadband pulse and one probe give the
whole modal picture in one run. Use this setup to find problem modes in small
rooms, studios or cabins, and to test where absorbers do the most good. The
energy history is also the quickest check that a lossy treatment actually
dissipates energy, since a rigid room conserves it exactly.

Builds on
---------
- resonant-cavity.py: a rigid box and its standing-wave modes
- template.py: MaterializedGeometry with a porous material

How to read the output
----------------------
The first block lists the lowest room modes. Measured peaks should match the
analytical f = (c/2) * sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2) to within 2%.
The second block shows the total energy in the room at a few instants after the
pulse: the rigid room keeps all of it, the treated room loses it steadily. Its
early decay (the first 10 dB) gives a T60 close to Sabine's estimate, which
assumes a diffuse field. The late decay is several times slower: the axial
modes that run along the rigid walls barely touch the two treated surfaces and
linger long after the rest of the field is gone.

References
----------
- Kuttruff, H., "Room Acoustics", 5th ed., Taylor & Francis (2009), ch. 3-4
- Sabine, W. C., "Reverberation", The American Architect (1900)

Estimated runtime: ~15 seconds (native backend)
"""

from dataclasses import replace

import numpy as np

from strata_fdtd import Box, FDTDSolver, GaussianPulse, RigidBoundary, UniformGrid
from strata_fdtd.geometry import MaterializedGeometry
from strata_fdtd.materials import FIBERGLASS_24

# 3.0 m x 2.4 m x 2.1 m room at 3 cm resolution (56 cells per wavelength at 200 Hz)
room_size = (3.0, 2.4, 2.1)
grid = UniformGrid(
    shape=(100, 80, 70),
    resolution=0.03,  # 3 cm
)

c = 343.0
source_pos = (0.51, 0.69, 0.39)  # off every symmetry plane, so all modes are driven
listener_pos = (2.37, 1.77, 1.53)
absorber = FIBERGLASS_24
absorber_depth = 0.12  # 12 cm porous layer = 4 cells


def build_room(treat_ceiling_and_rear_wall: bool) -> FDTDSolver:
    """Rigid shoebox room, optionally lined on two of its six surfaces."""
    Lx, Ly, Lz = room_size
    room = Box(min_corner=(0.0, 0.0, 0.0), max_corner=(Lx, Ly, Lz))
    geometry = MaterializedGeometry(room)
    if treat_ceiling_and_rear_wall:
        ceiling = Box(min_corner=(0.0, 0.0, Lz - absorber_depth), max_corner=(Lx, Ly, Lz))
        rear_wall = Box(
            min_corner=(Lx - absorber_depth, 0.0, 0.0), max_corner=(Lx, Ly, Lz - absorber_depth)
        )
        geometry.set_material(ceiling, absorber)
        geometry.set_material(rear_wall, absorber)

    solver = FDTDSolver(grid=grid)
    solver.set_geometry(geometry)
    solver.add_boundary(RigidBoundary())
    solver.add_source(
        GaussianPulse(position=source_pos, frequency=200.0, bandwidth=400.0, amplitude=100.0)
    )
    solver.add_probe("listener", position=listener_pos)
    return solver


def analytical_modes(count: int, max_order: int = 4) -> list[float]:
    """Lowest non-degenerate eigenfrequencies of a rigid shoebox."""
    Lx, Ly, Lz = room_size
    frequencies = []
    for nx in range(max_order + 1):
        for ny in range(max_order + 1):
            for nz in range(max_order + 1):
                if nx + ny + nz:
                    frequencies.append(
                        c / 2 * np.sqrt((nx / Lx) ** 2 + (ny / Ly) ** 2 + (nz / Lz) ** 2)
                    )
    unique: list[float] = []
    for f in sorted(frequencies):
        if not unique or f - unique[-1] > 2.0:
            unique.append(f)
    return unique[:count]


# ---------------------------------------------------------------------------
# 1. Modal frequencies of the rigid room
# ---------------------------------------------------------------------------
rigid = build_room(treat_ceiling_and_rear_wall=False)
print(f"Room: {room_size} m, grid {grid.shape} @ {grid.resolution * 1e2:.0f} cm")
print(f"Timestep: {rigid.dt:.2e} s")

rigid.run(duration=0.16, track_energy=True, energy_sample_interval=25)  # 6 Hz resolution
response = rigid.get_probe_data("listener")["listener"]
time_axis = np.arange(len(response)) * rigid.dt
n_fft = 1 << 17
freqs = np.fft.rfftfreq(n_fft, rigid.dt)
spectrum = np.abs(np.fft.rfft(response * (time_axis > 0.01), n_fft))
spectrum /= spectrum.max()

centre = spectrum[2:-2]  # a peak stands above both neighbours on either side
is_peak = (centre > spectrum[:-4]) & (centre > spectrum[1:-3])
is_peak &= (centre > spectrum[3:-1]) & (centre > spectrum[4:])
peak_freqs = freqs[2:-2][is_peak & (centre > 0.05) & (freqs[2:-2] < 250.0)]

print("\nMode   Measured (Hz)   Analytical (Hz)")
theory = analytical_modes(len(peak_freqs[:6]))
errors = []
for i, (measured, expected) in enumerate(zip(peak_freqs[:6], theory, strict=False), start=1):
    errors.append(abs(measured - expected) / expected * 100.0)
    print(f"{i:4d}   {measured:13.1f}   {expected:14.1f}")
print(f"Largest deviation: {max(errors, default=0.0):.1f}%")

# ---------------------------------------------------------------------------
# 2. Reverberation: rigid room versus treated room
# ---------------------------------------------------------------------------
report_times = (0.025, 0.05, 0.10, 0.15)
pulse_end = 0.010  # the 400 Hz-band pulse has finished injecting by 10 ms


def energy_decay(solver: FDTDSolver) -> tuple[np.ndarray, np.ndarray]:
    """Total sound energy after the pulse, in dB relative to the end of the pulse."""
    history = solver.get_energy_history()
    t = np.array([h[1] for h in history])
    energy = np.array([h[2] for h in history])
    first = np.argmin(np.abs(t - pulse_end))
    return t[first:], 10.0 * np.log10(energy[first:] / energy[first])


def sabine_t60() -> float:
    """T60 = 0.161 V / A, with A the treated area times the layer's mean absorption."""
    layer = replace(absorber, thickness=absorber_depth)
    band = 2.0 * np.pi * np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
    alpha = float(np.mean(layer.absorption_coefficient_layer(band, 1.204 * c)))
    Lx, Ly, Lz = room_size
    volume = Lx * Ly * Lz
    treated_area = Lx * Ly + Ly * Lz  # ceiling + rear wall
    return 0.161 * volume / (treated_area * alpha)


rigid_t, rigid_level = energy_decay(rigid)
treated = build_room(treat_ceiling_and_rear_wall=True)
treated.run(duration=0.3, track_energy=True, energy_sample_interval=25)
treated_t, treated_level = energy_decay(treated)

print("\nTotal sound energy after the pulse (dB relative to t = 10 ms)")
print(f"{'time':>6s}   {'rigid room':>10s}   {'treated room':>12s}")
for when in report_times:
    r = rigid_level[np.argmin(np.abs(rigid_t - when))]
    t = treated_level[np.argmin(np.abs(treated_t - when))]
    print(f"{when * 1e3:5.0f}   {r:10.1f}   {t:12.1f}")

# Early decay: time for the first 10 dB, scaled to 60 dB
early_10db = treated_t[np.argmax(treated_level < -10.0)] - pulse_end
# Late decay: least-squares slope over the last 50 ms of the record
late = treated_t >= treated_t[-1] - 0.05
late_slope = np.polyfit(treated_t[late], treated_level[late], 1)[0]
print(f"\nRigid room: {rigid_level[np.argmin(np.abs(rigid_t - 0.15))]:.2f} dB lost by 150 ms (no damping)")
print(f"Treated room: first 10 dB of decay in {early_10db * 1e3:.0f} ms, i.e. T60 = {6.0 * early_10db * 1e3:.0f} ms")
print(f"Treated room: late-decay slope (last 50 ms) corresponds to T60 = {60.0 / abs(late_slope) * 1e3:.0f} ms")
print(f"Sabine's estimate for the treated room: {sabine_t60() * 1e3:.0f} ms")
