# FDTD Examples Gallery

This directory contains curated example simulations for **Strata FDTD** (`strata_fdtd` v0.2). Each script is self-contained, runnable directly with Python, and compatible with the Web UI Examples Gallery and Simulation Builder.

## Directory Structure

```
examples/
├── index.json              # Gallery metadata (used by strata-web)
├── README.md               # This file
├── *.py                    # Runnable strata_fdtd v0.2 example scripts
├── *.svg                   # Thumbnail images for gallery cards
└── template.py             # Runnable starter template for new examples
```

## Available Examples

### Basics

1. **basic-pulse.py** — Gaussian pulse propagation
   - Grid: `100 × 100 × 100` (`UniformGrid`, 1 mm)
   - Concepts: `FDTDSolver`, `GaussianPulse`, `PML`, downstream pressure probe

2. **resonant-cavity.py** — Standing waves in a rectangular cavity
   - Grid: `100 × 100 × 150` (`UniformGrid`, 1 mm)
   - Concepts: `Box` SDF geometry, `RigidBoundary`, fundamental `(0, 0, 1)` mode nodes & antinodes

### Physics Demonstrations

3. **doppler-effect.py** — Moving-source Doppler frequency shift
   - Grid: `150 × 100 × 100` (`UniformGrid`, 1 mm)
   - Concepts: `solver.step()` trajectory injection, `HDF5ResultWriter`, FFT verification of Mach 0.15 shift

4. **interference.py** — Two-source interference pattern
   - Grid: `150 × 150 × 100` (`UniformGrid`, 1 mm)
   - Concepts: Coherent narrowband `GaussianPulse` tone bursts, constructive bisector & transverse fringes

### Transducers

5. **pzt-transducer.py** — Piezoelectric ultrasonic disc transducer
   - Grid: `150 × 150 × 200` (`UniformGrid`, 0.5 mm, water medium)
   - Concepts: `Cylinder` SDF PZT-5 disc (`SimpleMaterial`), `CircularMembraneSource`, axial & off-axis probes

### Metamaterials

6. **acoustic-lens.py** — Concentric stepped-index GRIN focusing lens
   - Grid: `200 × 200 × 150` (`UniformGrid`, 0.5 mm)
   - Concepts: CSG `Cylinder` + `Difference` rings, `MaterializedGeometry`, planar `GaussianPulse` (`source_type="plane"`)

### Imaging & Advanced Topics

7. **phased-array.py** — Electronic beam steering with a 16-element phased array
   - Grid: `200 × 150 × 200` (`UniformGrid`, 0.5 mm, water medium)
   - Concepts: `DelayedWaveform`, 16 `CircularMembraneSource` elements, +20° steered main lobe

8. **nonuniform-grid.py** — Variable-resolution adaptive grid
   - Grid: `100 × 100 × 200` (`NonuniformGrid.from_stretch`, 0.5 mm finest spacing)
   - Concepts: Geometric cell stretching, memory savings vs. uniform grids, CFL timestep scaling

### Architectural & Environmental Acoustics

9. **noise-barrier.py** — Insertion loss of a thin rigid screen
   - Grid: `150 × 80 × 80` (`UniformGrid`, 2 mm)
   - Concepts: with/without-barrier transfer function from two runs, `Box` + `Difference`
     screen, Fresnel number and the Kurze-Anderson formula, height sweep

10. **room-acoustics.py** — Shoebox room modes and reverberation
    - Grid: `100 × 80 × 70` (`UniformGrid`, 3 cm, 3.0 m × 2.4 m × 2.1 m room)
    - Concepts: `RigidBoundary` room, modal frequencies from an impulse-response FFT,
      `MaterializedGeometry` porous lining, total-energy decay (`track_energy`), Sabine's T60

### Parametric Studies

11. **absorber-thickness-sweep.py** — Absorption of a porous layer vs. its thickness
    - Grid: `12 × 12 × 260` per case (`UniformGrid`, 2 mm impedance tube)
    - Concepts: repeated `FDTDSolver` runs in a loop, `set_material_box`, `PML` as an anechoic
      tube end, incident/reflected time gating, FDTD vs. Johnson-Champoux-Allard layer model

### Imaging (advanced)

12. **ultrasound-bscan.py** — Pulse-echo B-scan of a rigid sphere in water
    - Grid: `75 × 50 × 112` per A-line (`UniformGrid`, 0.4 mm, 17 transducer positions)
    - Concepts: many short runs assembled into one image, back-wall echo as depth calibration,
      Hilbert envelope and log-compressed B-mode map, monostatic echo geometry

### Metamaterials (periodic structures)

13. **sonic-crystal.py** — Band gap of a finite lattice of rigid spheres
    - Grid: `140 × 140 × 150` (`UniformGrid`, 1 mm)
    - Concepts: `Sphere` + `Union` lattice voxelized one layer at a time, reference-run
      transmission spectrum, Bragg gap at c/(2a) without periodic boundaries

## Running Examples

### From the Command Line

Run any example directly in a working or scratch directory (the single-solver examples
write `results.h5`; the multi-run examples 9-13 print their results and a summary table):

```bash
python strata-web/public/examples/basic-pulse.py
python strata-web/public/examples/sonic-crystal.py
```

Every listed script and thumbnail is checked by `tests/test_gallery_examples.py`, which also
executes each script with a capped step count so the gallery cannot drift from the API.

### From the Web UI

1. Open the Examples Gallery in `strata-web`
2. Browse examples by category or difficulty
3. Click **View Code** to inspect or copy the full `strata_fdtd` v0.2 script

## Creating New Examples

Copy `template.py` (which also demonstrates `MaterializedGeometry` and `PorousMaterial` and executes out of the box):

```bash
cp strata-web/public/examples/template.py my-simulation.py
python my-simulation.py
```
