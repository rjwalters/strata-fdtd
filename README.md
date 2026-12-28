# Strata FDTD

**FDTD acoustic simulation toolchain for loudspeaker design and metamaterials**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Strata FDTD is a comprehensive Python package for 3D acoustic simulation using the Finite-Difference Time-Domain (FDTD) method. It features native C++ kernels with OpenMP parallelization (10-75x speedup), GPU acceleration, and a complete toolkit for designing loudspeaker enclosures and acoustic metamaterials.

## Features

### Core FDTD Solver
- **High-performance 3D acoustic FDTD** with pressure-velocity formulation
- **Native C++ kernels** with OpenMP parallelization (10-75x faster than pure Python)
- **GPU acceleration** via PyTorch for large-scale simulations
- **Uniform and nonuniform grids** for adaptive resolution
- **Advanced boundary conditions**: PML (Perfectly Matched Layer), rigid walls, radiation impedance
- **Frequency-dependent materials** that follow their models in the time domain and can only absorb energy

### Electromagnetic Solver
- **Yee-grid FDTD for Maxwell's equations** in 1D, 2D and 3D (`strata_fdtd.em`), sharing the staggered grid, CPML and pole-based materials of the acoustic solver
- **Dielectric, conducting, Debye and Lorentz media** with one auxiliary equation per pole, checked against Fresnel coefficients and the exact reflection of the scheme
- **Current sheet and dipole sources** for plane waves, line currents and point dipoles

### Loudspeaker Drivers
- **Moving-coil drivers** from Thiele-Small values, coupled both ways to the air: box, port and cabinet effects come out of the simulation
- **Electrical impedance, cone movement and level per volt** from one run
- **Far-field projection**: response at any distance and angle from a small grid

### Geometry Modeling
- **SDF (Signed Distance Function) primitives**: boxes, spheres, cylinders, cones, horns
- **CSG operations**: union, intersection, difference, smooth blending
- **Parametric geometry** for optimization workflows
- **Loudspeaker enclosure** templates (tower, bookshelf designs)
- **Helmholtz resonator** arrays and metamaterial unit cells

### Manufacturing Tools
- **Slice/Stack lamination** for composite structures
- **Manufacturing constraints** checking (minimum wall thickness, gaps, connectivity)
- **CAD export**: DXF (laser cutting), STL (3D printing), JSON (data interchange)

### Visualization
- **Desktop app** (Tauri) with 3D pressure field rendering, spectrum plots, waterfall plots, and a system tray menu for reopening recent simulations
- **Real-time playback** controls for time-domain visualization
- **Web viewer** for sharing results

## Installation

### Basic Installation

```bash
pip install strata-fdtd
```

### With Native C++ Kernels (Recommended)

**macOS:**
```bash
brew install cmake libomp
pip install strata-fdtd[native]
```

**Linux:**
```bash
sudo apt install cmake g++ libomp-dev
pip install strata-fdtd[native]
```

**Windows:**
```bash
# Install Visual Studio Build Tools and CMake first
pip install strata-fdtd[native]
```

### Optional Features

```bash
# GPU acceleration (requires CUDA)
pip install strata-fdtd[gpu]

# Geometry modeling and CAD export
pip install strata-fdtd[geometry]

# Full installation (all features)
pip install strata-fdtd[all]
```

## Quick Start

```python
from strata_fdtd import FDTDSolver, GaussianPulse, PML, UniformGrid
from strata_fdtd.io import HDF5ResultReader

# Create simulation grid (100x100x100 cells, 1mm resolution)
grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)

# Create solver and add PML absorbing boundaries
solver = FDTDSolver(
    grid=grid,
    backend="auto",  # Uses C++ native kernels when installed
)
solver.add_boundary(PML(depth=10))

# Add Gaussian pulse source at center
solver.add_source(GaussianPulse(
    position=(50, 50, 50),
    frequency=1000,  # 1 kHz
    amplitude=1.0,
))

# Add probe to record pressure
solver.add_probe("output", position=(75, 50, 50))

# Run simulation and stream results to HDF5
solver.run(steps=1000, output_file="results.h5")

# Analyze results
with HDF5ResultReader("results.h5") as reader:
    pressure = reader.load_probe("output")
print(f"Recorded {len(pressure)} samples")
```

## Performance

Strata FDTD delivers exceptional performance through optimized native kernels:

| Grid Size | Python | Native C++ | GPU | Speedup |
|-----------|--------|-----------|-----|---------|
| 50³       | 28 M cells/s | 72 M cells/s | 450 M cells/s | 2.6x / 16x |
| 100³      | 32 M cells/s | 531 M cells/s | 2100 M cells/s | 16.4x / 65x |
| 200³      | 33 M cells/s | 2469 M cells/s | 8500 M cells/s | 75x / 258x |

*Benchmarked on Apple M1 Max (28 threads) and NVIDIA A100 GPU*

## Documentation

- [Getting Started](docs/getting-started.md) - Installation and first simulation
- [API Reference](docs/api-reference.md) - Complete API documentation
- [CLI Reference](docs/cli-reference.md) - Command-line tool usage
- [Viewer Guide](docs/viewer-guide.md) - Web viewer for HDF5 results
- [Troubleshooting](docs/troubleshooting.md) - Common issues and solutions
- [Electromagnetic Solver](docs/em-solver.md) - Maxwell's equations on the Yee grid in 1D, 2D and 3D

## Examples

Check out the `examples/` directory for complete examples:

- **basic_pulse.py** - Simple Gaussian pulse propagation
- **em/plane_wave_1d.py** - Electromagnetic plane wave in free space against the analytic solution
- **em/dielectric_slab.py** - Fresnel coefficients of a dielectric slab from two runs of one pulse
- **sdf_csg/helmholtz_resonator.py** - Helmholtz resonator design
- **loudspeaker_response.py** - Sealed and ported box: level at 1 m, impedance, cone movement
- **sdf_csg/ported_enclosure.py** - Loudspeaker enclosure with port

Run examples via CLI. Pass `--snapshot-interval` so the HDF5 file contains pressure snapshots that the viewer can play back:

```bash
fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
```

The snapshots of `basic_pulse.py` show the pulse expanding from the source at x = 25 mm towards the probe at x = 75 mm:

![basic_pulse pressure field at steps 50, 100 and 150 on the mid-plane through source and probe: red and blue rings expanding and reflecting off the rigid domain walls](docs/images/basic-pulse-pressure-field.png)

Load the same file into the [web viewer](docs/viewer-guide.md) to scrub through the frames in 3D or on a slice, and to plot the probe data:

![The web viewer with basic_pulse.h5 loaded: pressure field point cloud, playback controls and the probe time series](docs/images/viewer-3d-pressure-field.png)

## Command-Line Interface

```bash
# Run simulation from Python script
fdtd-compute sim.py --output results.h5

# Specify backend
fdtd-compute sim.py --backend native --output results.h5

# Control thread count
export OMP_NUM_THREADS=8
fdtd-compute sim.py --backend native --output results.h5
```

## Development

### Building from Source

```bash
git clone https://github.com/2AMLogic/strata-fdtd.git
cd strata-fdtd
pip install -e ".[dev,native]"
```

### Running Tests

```bash
pytest tests/ -v
```

### Benchmarking

```bash
# Profile FDTD solver
python benchmarks/profile_fdtd.py --size 100 --steps 100

# Benchmark ADE materials
python benchmarks/benchmark_ade.py
```

## Contributing

Contributions welcome! Please open an issue or pull request on GitHub.

## Related Projects

This package was extracted from [ml-audio-codecs](https://github.com/rjwalters/ml-audio-codecs) to provide a focused, public toolkit for FDTD acoustic simulation.

**Sister project — FEM/EM:** [geode-fem](https://github.com/2AMLogic/geode-fem) is a [Burn](https://burn.dev)-based (Rust) high-order finite-element / discontinuous-Galerkin EM solver. It targets the same physics families as Strata (resonators, eigenmodes, scattering) using a complementary discretization. Strata covers FDTD time-domain across acoustic and (planned) electromagnetics; GEODE-FEM covers FEM/DG eigenmode and frequency-domain EM. The two projects use Mie resonances as a shared cross-check benchmark and may eventually share a `wave-core` crate for materials, geometry, and PML.

**Inspiration:** [AWS Labs Palace](https://awslabs.github.io/palace/stable/) is the open-source FEM EM solver that GEODE-FEM is reimplementing in Rust + Burn. [crutcher/palace_whiteroom](https://github.com/crutcher/palace_whiteroom) is a clean-room dissection of Palace into a layered specification that GEODE-FEM is built against.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use Strata FDTD in your research, please cite:

```bibtex
@software{strata_fdtd,
  title = {Strata FDTD: FDTD Acoustic Simulation Toolchain},
  author = {Walters, R.},
  year = {2024},
  url = {https://github.com/2AMLogic/strata-fdtd}
}
```

## Support

- **GitHub Issues**: https://github.com/2AMLogic/strata-fdtd/issues
- **Documentation**: https://github.com/2AMLogic/strata-fdtd/tree/main/docs
