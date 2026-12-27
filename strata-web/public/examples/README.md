# FDTD Examples Gallery

This directory contains curated example simulations for **Strata FDTD** (`strata_fdtd` v0.2). Each script is self-contained, runnable directly with Python, and compatible with the Web UI Examples Gallery and Simulation Builder.

## Directory Structure

```
examples/
├── index.json              # Gallery metadata (used by strata-web)
├── README.md               # This file
├── *.py                    # Runnable strata_fdtd v0.2 example scripts
├── *.png                   # Simulation thumbnails for gallery cards (generated)
├── *.svg                   # Hand-drawn placeholder thumbnails (fallbacks)
└── template.py             # Runnable starter template for new examples
```

## Thumbnails

Each gallery card shows `<id>.png`: a 400 × 300 px frame rendered from a real run of
that example at its full grid size and duration. The image is a 2-D slice of the
pressure field in physical coordinates (red = positive, blue = negative), with the
example title, the simulation time and the step of the frame in the band at the top.
The `*.svg` files are the original hand-drawn placeholders, kept in the repository as
fallbacks; `index.json` points every entry at its `.png`.

Regenerate the thumbnails after changing an example script (about 2–3 minutes with the
native kernels; needs `strata_fdtd` and `matplotlib`):

```bash
python scripts/generate_example_thumbnails.py                     # every entry
python scripts/generate_example_thumbnails.py --only acoustic-lens
python scripts/generate_example_thumbnails.py --output-dir /tmp   # scratch output
```

The generator takes the example list from `index.json` and runs each script unmodified
in a scratch directory, capturing the pressure field through a `FDTDSolver.step` hook.
`THUMBNAIL_SPECS` in the script names the slice plane, the frame time and an optional
crop for each entry; an entry without a spec gets the most energetic frame of a central
`xz` slice. It writes `<id>.png` (under 100 KB) and exits non-zero, naming the entry,
if a script fails, produces a blank image or exceeds the size budget. When adding an
entry, set its `thumbnail` to `<id>.png` and run the generator.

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

## Running Examples

### From the Command Line

Run any example directly in a working or scratch directory (each script writes `results.h5`):

```bash
python strata-web/public/examples/basic-pulse.py
```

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
