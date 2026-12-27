# Changelog

All notable changes to Strata FDTD will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `TriangleMesh` (STL files and `manifold3d` solids) and `voxelize_solids`
- `FDTDSolver.run(steps=...)` as an alternative to `duration`
- CUDA as well as Apple GPU support in `GPUFDTDSolver`
- `FDTDSolver.add_driver` and `DriverParameters`: rigid-piston moving-coil driver with two-way coupling to the air (CPU backends, uniform grids)
- `FDTDSolver.add_far_field_surface`: pressure at any point outside a recording box
- `examples/loudspeaker_response.py`

### Changed
- On macOS, importing the package sets `KMP_DUPLICATE_LIB_OK=TRUE` if it is unset, so that
  the native kernels and PyTorch can load together
- Material poles that would amplify sound raise `ValueError` (density needs `delta_chi >= 0`, modulus `<= 0`)
- A material faster than air reduces the timestep; set its region before adding boundaries, drivers or far-field surfaces
- Python 3.11 or later is required (was 3.10), so the lockfile can take current Pillow, filelock and torch
- The lockfiles are refreshed within their existing ranges, `happy-dom` is 21, and `dompurify` is overridden to 3.5.2 because
  `monaco-editor` pins an older one. The desktop release workflow moves to Node 22 and pnpm 10.29.3, as CI already uses
- The workspace pins pnpm 10.29.3 in `package.json`. Other pnpm releases either switch to it or refuse to install,
  because pnpm 9 ignores the `dompurify` override and would rewrite the lockfile without it
- Building the desktop app requires Rust 1.97 or later (the crate declared 1.77.2, which its locked dependencies no longer supported)

### Removed
- `Pole.fdtd_coefficients`, and the ADE and `compute_divergence*` functions in `_kernels`

### Fixed
- Installed builds now use the compiled kernels; an import error had silently disabled them
- `PML` was a plain damping sponge. It is now a convolutional PML. With 10 cells, echoes of a 2 kHz pulse on a 10 mm grid
  fall from about -29 dB to -80 dB in the worst direction. Open-air results from earlier versions can be wrong by several dB.
  `GPUFDTDSolver` and `BatchedGPUFDTDSolver` still use the old sponge
- Porous and viscoelastic materials lose energy and match their models; they could amplify sound
- The `benchmarks/` scripts import and run again: they used module names removed by the reorganization,
  put `src/` ahead of an installed build's compiled kernels, and `benchmark_ade.py` built pole materials
  the solver now refuses. A test now imports every script in CI

## [0.1.0] - 2024-12-14

### Added
- Initial public release of Strata FDTD
- Core 3D acoustic FDTD solver with pressure-velocity formulation
- Native C++ kernels with OpenMP parallelization (10-75x speedup)
- GPU-accelerated solver via PyTorch
- Complete materials system with ADE (Auxiliary Differential Equation) support
- Frequency-dependent porous materials (Debye poles)
- Solid materials and resonators (Lorentz poles)
- Geometry modeling with SDF (Signed Distance Functions)
- CSG operations (union, intersection, difference, smooth variants)
- Parametric geometry for optimization workflows
- Loudspeaker enclosure templates (tower, bookshelf designs)
- Helmholtz resonator arrays
- Manufacturing tools (lamination, constraint checking)
- CAD export (DXF for laser cutting, STL for 3D printing, JSON)
- HDF5-based I/O for simulation results
- Desktop visualization app (Tauri) with 3D rendering
- Command-line interface (fdtd-compute)
- Comprehensive test suite (15.8K lines, 27 test files)
- Complete documentation (7 guides)
- Example scripts and benchmarks

### Migration Notes
- Migrated from private ml-audio-codecs repository
- Reorganized package structure: metamaterial → strata_fdtd
- Modular organization with clear subpackages:
  - `strata_fdtd.core` - Core FDTD solver
  - `strata_fdtd.boundaries` - Boundary conditions (PML, rigid walls)
  - `strata_fdtd.materials` - Acoustic materials
  - `strata_fdtd.geometry` - Geometric modeling (SDF, CSG, primitives)
  - `strata_fdtd.manufacturing` - Lamination and export tools
  - `strata_fdtd.io` - HDF5 I/O
  - `strata_fdtd.analysis` - Post-processing (A/C weighting, SPL)
  - `strata_fdtd.cli` - Command-line interface

### Changed
- Renamed C++ extension: `_fdtd_kernels` → `_kernels`
- Updated all import paths throughout codebase
- Modernized build system: scikit-build-core for C++ extensions
- Updated pyproject.toml with optional dependency groups

### Technical Details
- Python 3.10+ required
- Dependencies: numpy, scipy, h5py, click, rich, psutil
- Optional dependencies: torch (GPU), ezdxf/numpy-stl (CAD export)
- C++ extension: pybind11 with CMake build system
- OpenMP support for parallelization
- SIMD vectorization (NEON on ARM64, SSE4.2/AVX2 on x86_64)

### Planned
- PyPI package release
- Conda package
- Documentation website (GitHub Pages or Read the Docs)
- Additional examples (horn loudspeakers, metamaterial designs)
- Web-based viewer (complementing desktop app)
- Improved GPU backend with multi-GPU support
- MPI support for distributed simulations

---

**Legend:**
- `Added` for new features
- `Changed` for changes in existing functionality
- `Deprecated` for soon-to-be removed features
- `Removed` for now removed features
- `Fixed` for any bug fixes
- `Security` in case of vulnerabilities
