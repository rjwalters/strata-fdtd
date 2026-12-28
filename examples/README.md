# FDTD Simulation Examples

This directory contains example simulation scripts demonstrating various features of the strata_fdtd FDTD simulator.

## Running Examples

```bash
# Run any example directly (basic_pulse.py saves a snapshot every 25 steps)
python examples/basic_pulse.py

# Or using the CLI tool, with a progress bar and snapshots for the viewer
fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
```

To look at a results file, start the web viewer (`pnpm --filter @strata/ui build && pnpm --filter strata-web dev` from the repository root), open http://localhost:5173/viewer and drop the `.h5` file on the upload area. See the [Viewer Guide](../docs/viewer-guide.md).

## Example Index

### Basic Examples

| Example | Description | Grid Size | Runtime | Features |
|---------|-------------|-----------|---------|----------|
| `basic_pulse.py` | Gaussian pulse in free field | 100³ | ~30s | Basic FDTD, source, probe |
| `multiple_probes.py` | Distance-dependent arrival times | 100³ | ~30s | Multiple probes, arrival time analysis |
| `material_sphere.py` | Scattering from water sphere | 100³ | ~45s | Materials, scattering, impedance |
| `nonuniform_grid.py` | Adaptive resolution demonstration | 80³ | ~40s | Nonuniform grids, memory savings |

### Loudspeaker Design Examples

| Example | Description | Features |
|---------|-------------|----------|
| `loudspeaker_response.py` | Sealed and ported box from data-sheet values: level at 1 m, impedance, cone movement | Coupled driver, far-field surface |
| `sealed_subwoofer.py` | Sealed subwoofer with membrane source | Membrane source, enclosure geometry, impulse response |
| `sdf_csg/helmholtz_resonator.py` | SDF-based resonator | SDF primitives, CSG |
| `sdf_csg/ported_enclosure.py` | Ported loudspeaker enclosure | SDF, complex geometry |
| `sdf_csg/metamaterial_unit_cell.py` | Periodic metamaterial unit cell | SDF, unit cells |

### Advanced Examples

| Example | Description | Grid Size | Runtime | Features |
|---------|-------------|-----------|---------|----------|
| `pzt_transducer.py` | Phased transducer array | 150×100×100 | ~60s | Beam steering, directivity |
| `organ_pipes.py` | Quarter-wave resonator array | 120×120×200 | ~90s | Resonators, standing waves |
| `waveguide.py` | Rectangular acoustic waveguide | 64×64×256 | ~45s | Waveguide modes, cutoff frequencies |
| `frequency_sweep.py` | Chirp source for bandwidth test | 100³ | ~30s | Chirp source, FFT analysis |

### Electromagnetic Examples

The `em/` directory runs Maxwell's equations with the same Yee-grid machinery
(see [em/README.md](em/README.md) and [docs/em-solver.md](../../docs/em-solver.md)).

| Example | Description | Grid Size | Runtime | Features |
|---------|-------------|-----------|---------|----------|
| `em/plane_wave_1d.py` | Free-space plane wave against the analytic solution | 800×1×1 | ~3s | `EMFDTDSolver`, `CurrentSheet`, `EMPML`, probes |
| `em/dielectric_slab.py` | Fresnel and Airy coefficients of a slab | 1200×1×1 | ~2s | `Dielectric`, `measure_slab`, reference runs |

## Example Categories

### 1. Getting Started
- **basic_pulse.py** - Your first FDTD simulation
- **multiple_probes.py** - Understanding wave propagation

Start here if you're new to FDTD.

### 2. Materials and Geometry
- **material_sphere.py** - Adding solid objects
- **sdf_csg/** - Complex geometries with CSG

Learn how to build 3D structures.

### 3. Advanced Techniques
- **nonuniform_grid.py** - Memory-efficient simulations
- **pzt_transducer.py** - Phased arrays and beam steering
- **organ_pipes.py** - Resonant systems and standing waves
- **waveguide.py** - Waveguide modes and cutoff frequencies
- **frequency_sweep.py** - Broadband frequency analysis

Explore advanced solver features.

### 4. Loudspeaker Design
- **sealed_subwoofer.py** - Sealed enclosure with circular membrane driver
- **sdf_csg/ported_enclosure.py** - Bass-reflex enclosure using CSG primitives

Design acoustic devices.

### 5. Electromagnetics
- **em/plane_wave_1d.py** - Plane wave in free space against the analytic solution
- **em/dielectric_slab.py** - Fresnel coefficients of a dielectric slab

Use the Yee grid for Maxwell's equations.

## Creating Your Own Examples

Use this template:

```python
"""
Example: [Brief description]
==========================
[Longer description of what this demonstrates]

Expected runtime: ~X seconds on modern hardware
Output: results.h5
"""

from strata_fdtd import FDTDSolver, GaussianPulse

# 1. Create solver with grid parameters
solver = FDTDSolver(shape=(100, 100, 100), resolution=1e-3)

# 2. Add sources and probes
solver.add_source(GaussianPulse(
    position=(0.025, 0.05, 0.05),
    frequency=40e3,
))
solver.add_probe("probe1", position=(0.075, 0.05, 0.05))

# 3. Run simulation
solver.run(duration=0.001, output_file="results.h5")

print("✓ Simulation complete!")
print("Upload results.h5 to the Viewer to visualize.")
```

## Example Naming Convention

- **Purpose-based**: `feature_test.py` (e.g., `nonuniform_grid.py`)
- **Application-based**: `device_type.py` (e.g., `pzt_transducer.py`)
- **Descriptive**: Clear, lowercase with underscores

## Output Files

Each example generates:
- **results.h5** - HDF5 file with probe data, plus pressure snapshots when the example saves them (about 76 MB for `basic_pulse.py`)
- **[example]_analysis.png** - Optional analysis plots (if script creates them)

**Note**: Results files are gitignored (.h5 files are large).

## Getting Help

- **Documentation**: See [docs/](../docs/) directory
- **Getting Started**: [docs/getting-started.md](../docs/getting-started.md)
- **API Reference**: [docs/api-reference.md](../docs/api-reference.md)
- **Troubleshooting**: [docs/troubleshooting.md](../docs/troubleshooting.md)

## Contributing Examples

To contribute a new example:

1. Create a well-documented script in `examples/`
2. Follow the naming convention
3. Include docstring with description and expected runtime
4. Test on a standard machine (document actual runtime)
5. Add entry to this README
6. Submit PR with label `documentation`

---

**Note**: All basic and advanced examples listed above are implemented and ready to run. Loudspeaker design examples may require additional dependencies.
