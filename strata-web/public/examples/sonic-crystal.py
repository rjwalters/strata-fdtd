"""
Sonic Crystal Band Gap
======================

Learning objectives
-------------------
- Build a periodic scatterer array (a finite sonic crystal of rigid spheres)
  from Sphere and Union SDFs, voxelizing one lattice layer and tiling it
- Measure a transmission spectrum as the ratio of two runs: crystal in, crystal
  out, so that the source spectrum and propagation cancel
- See Bragg reflection in a finite crystal: a stop band centred near c/(2a)
  for waves travelling along a lattice constant a

When to use this technique
--------------------------
Use a reference run whenever a small effect sits on top of a large one: the
ratio of two simulations with identical sources and probes isolates the
scattering of an inserted object. Use periodic arrays of rigid scatterers when
you need a frequency-selective wall or filter without absorbers: the band gap
is set by the lattice constant, not by the material, so it scales to any
frequency. No periodic boundary conditions are needed here because the crystal
spans the whole cross-section of the domain and the wave arrives as a plane.

Builds on
---------
- acoustic-lens.py: a plane-wave source and CSG geometry
- pzt-transducer.py: Sphere-like scatterers in a PML-lined domain

How to read the output
----------------------
The table gives the transmission T(f) = 20*log10(|P_crystal|/|P_reference|) in
1 kHz bands. Expect T within about 3 dB of 0 dB in the pass bands and a dip
of well over 10 dB centred close to the Bragg frequency c/(2a) = 8.6 kHz for
a = 20 mm. The summary line reports the frequency range where T is below
-10 dB: that is the band gap. With only four layers the gap is a few kHz wide
and about 20 dB deep; more layers make it deeper but not much wider.

References
----------
- Kushwaha, M. S., Halevi, P., Dobrzynski, L. and Djafarirouhani, B.,
  "Acoustic band structure of periodic elastic composites", Phys. Rev. Lett. 71,
  2022 (1993)
- Sanchez-Perez, J. V. et al., "Sound attenuation by a two-dimensional array
  of rigid cylinders in air", Phys. Rev. Lett. 80, 5325 (1998)
- Martinez-Sala, R. et al., "Control of acoustic propagation in a band-gap
  structure", Nature 378, 241 (1995), for the 3D case of spheres in air

Estimated runtime: ~12 seconds (native backend)
"""

import numpy as np

from strata_fdtd import FDTDSolver, GaussianPulse, PML, Sphere, Union, UniformGrid

# Simple cubic lattice of rigid spheres in air, 4 layers deep along z
lattice_constant = 0.020  # a = 20 mm -> Bragg frequency c/(2a) = 8.6 kHz
sphere_radius = 0.008  # r/a = 0.4, filling fraction 27 %
n_cells = 7  # the crystal spans the whole 140 mm width, so no wave slips past it
n_layers = 4
resolution = 1e-3  # 1 mm (8.6 cells per wavelength at the Bragg frequency)
width = int(n_cells * lattice_constant / resolution)  # 140 cells
source_z = 14  # just in front of the absorbing layer
crystal_z0 = 35
probe_z = 130
length = 150

grid = UniformGrid(shape=(width, width, length), resolution=resolution)
c = 343.0
frequency = 8e3  # broadband pulse covering 4-12 kHz
bandwidth = 8e3

# Voxelize one lattice layer on a thin slab and tile it: evaluating 196 spheres
# over the full grid would be slow, evaluating 49 on a slab is quick
cells_per_a = int(round(lattice_constant / resolution))
slab = UniformGrid(shape=(width, width, cells_per_a), resolution=resolution)
centres = [
    ((i + 0.5) * lattice_constant, (j + 0.5) * lattice_constant, lattice_constant / 2)
    for i in range(n_cells)
    for j in range(n_cells)
]
layer = Union(*[Sphere(center=centre, radius=sphere_radius) for centre in centres]).voxelize(slab)

crystal = np.zeros(grid.shape, dtype=bool)  # True inside a sphere
for k in range(n_layers):
    z = crystal_z0 + cells_per_a // 2 + k * cells_per_a
    crystal[:, :, z - cells_per_a // 2 : z + cells_per_a // 2] = layer
print(f"Grid: {grid.shape} @ {resolution * 1e3:.0f} mm")
print(f"Crystal: {n_cells} x {n_cells} x {n_layers} spheres, a = {lattice_constant * 1e3:.0f} mm, "
      f"r/a = {sphere_radius / lattice_constant:.1f}, {crystal.sum():,} solid cells")
print(f"Bragg frequency c/(2a) = {c / (2 * lattice_constant) / 1e3:.2f} kHz")


def transmission_probe(air_mask: np.ndarray) -> np.ndarray:
    """Pressure behind the crystal (or behind nothing) for a plane pulse from below."""
    solver = FDTDSolver(grid=grid)
    solver.set_geometry(air_mask)
    solver.add_boundary(PML(depth=10))
    solver.add_source(
        GaussianPulse(
            position={"axis": 2, "index": source_z},
            frequency=frequency,
            bandwidth=bandwidth,
            amplitude=1000.0,
            source_type="plane",
        )
    )
    solver.add_probe("behind", position=(width * resolution / 2, width * resolution / 2, probe_z * resolution))
    solver.run(duration=1.1e-3)
    return solver.get_probe_data("behind")["behind"].copy()


dt = FDTDSolver(grid=grid).dt
reference = transmission_probe(np.ones(grid.shape, dtype=bool))
through = transmission_probe(~crystal)

n_fft = 8192
freqs = np.fft.rfftfreq(n_fft, dt)
ref_spectrum = np.abs(np.fft.rfft(reference, n_fft))
crystal_spectrum = np.abs(np.fft.rfft(through, n_fft))
transmission = 20.0 * np.log10(crystal_spectrum / ref_spectrum)

print(f"Timestep: {dt:.2e} s ({int(np.ceil(1.1e-3 / dt))} steps per run)")
print("\nFrequency   Transmission (dB)")
for f in range(5, 13):
    band = (freqs > (f - 0.25) * 1e3) & (freqs < (f + 0.25) * 1e3)
    level = 10.0 * np.log10(np.mean(crystal_spectrum[band] ** 2) / np.mean(ref_spectrum[band] ** 2))
    print(f"  {f:2d} kHz     {level:6.1f}")

in_gap = (freqs > 4e3) & (freqs < 12e3) & (transmission < -10.0)
if in_gap.any():
    gap_freqs, gap_level = freqs[in_gap], transmission[in_gap]
    deepest = int(np.argmin(gap_level))
    print(f"\nBand gap (T < -10 dB): {gap_freqs[0] / 1e3:.2f} - {gap_freqs[-1] / 1e3:.2f} kHz, "
          f"centred at {0.5 * (gap_freqs[0] + gap_freqs[-1]) / 1e3:.2f} kHz")
    print(f"Deepest dip {gap_level[deepest]:.1f} dB at {gap_freqs[deepest] / 1e3:.2f} kHz")
else:
    print("\nNo frequency with T < -10 dB: the run was too short to resolve the gap")
