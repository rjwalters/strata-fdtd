# Getting Started with FDTD Acoustic Simulator

This guide walks you through your first FDTD (Finite-Difference Time-Domain) acoustic simulation, from installation to visualization.

## Prerequisites

Before you begin, ensure you have:

- **Python 3.11 or later** installed
- **pip** or **[uv](https://docs.astral.sh/uv/)** package manager
- **8GB+ RAM** for running simulations
- **Modern web browser** with WebGL 2.0 support (for visualization)
- **Node.js 22.19 or later** and **pnpm 10.29.3** (for web visualizer)

Optional but recommended:
- **C++ compiler** and **CMake** (for 10-20x performance boost with native backend)
- **Multi-core CPU** (for parallel computation)

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/rjwalters/ml-audio-codecs.git
cd ml-audio-codecs
```

### Step 2: Install Python Package

**Option A: Using uv (recommended)**

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install with native performance
uv sync --extra native

# Activate virtual environment
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

On **Apple Silicon**, the `gpu` and `all` extras require **macOS 14 (Sonoma) or later** when you install from `uv.lock`.
Both extras include PyTorch 2.16.0, whose wheels target macOS 14. On macOS 13, use `uv sync --frozen --extra native` for the CPU solver.

**Option B: Using pip**

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On macOS/Linux

# Install with native performance
pip install -e ".[native]"
```

### Step 3: Verify Installation

```bash
# Check that the package is installed
python -c "from strata_fdtd import FDTDSolver; print('✓ FDTD installed successfully')"

# Check if native kernels are available (optional but recommended)
python -c "from strata_fdtd.core.solver import has_native_kernels, get_native_info; print(f'Native kernels: {has_native_kernels()}'); print(get_native_info() if has_native_kernels() else 'Install with: pip install -e \".[native]\"')"
```

If native kernels are available, you should see information about OpenMP threads and compiler version.

### Step 4: Install the Web Viewer (Optional)

To visualize simulation results, install the web-based viewer. It is the `strata-web` package of the repository's pnpm workspace, so run these from the repository root:

```bash
# Install pnpm if not already installed (the version pinned in package.json)
npm install -g pnpm@10.29.3

# Install workspace dependencies (approve the esbuild build script if pnpm asks)
pnpm install

# Build the shared UI library that strata-web imports
pnpm --filter @strata/ui build

# Start development server
pnpm --filter strata-web dev
```

The viewer will be available at http://localhost:5173/viewer.

## Your First Simulation

Let's create a simple simulation of a Gaussian pulse propagating through air.

The toolchain has three parts. A simulation script (written by hand or with the Builder in the desktop app) sets up the solver; the `fdtd-compute` command runs it and writes an HDF5 file with probe data and pressure snapshots; the web viewer and Python then read that file.

```mermaid
flowchart LR
    A["Simulation script<br/>or Builder"] --> B["fdtd-compute<br/>runs solver.run()"]
    B --> C["results.h5<br/>probes + pressure snapshots"]
    C -->|upload| D["Web viewer<br/>3D, slice, probe plots, export"]
    C -->|h5py / HDF5ResultReader| E["Python analysis<br/>plots, FFT"]
```

### Step 1: Create a Simulation Script

Create a new file called `my_first_sim.py`:

```python
"""
My First FDTD Simulation
========================
A Gaussian pulse propagating through air in a 100mm cube.
"""

from strata_fdtd import (
    GaussianPulse,
    FDTDSolver,
)
from strata_fdtd.core.solver import get_native_info

# Create the FDTD solver
# - 100x100x100 cells
# - 1mm resolution
# - Total domain: 100mm x 100mm x 100mm
# - CFL condition automatically determines timestep
solver = FDTDSolver(
    shape=(100, 100, 100),
    resolution=1e-3  # 1mm in meters
)

# Add a Gaussian pulse source
# - 40 kHz center frequency
# - Located 25mm from the origin
solver.add_source(
    GaussianPulse(
        position=(0.025, 0.05, 0.05),  # x=25mm, y=50mm, z=50mm (meters)
        frequency=40e3,  # 40 kHz
        amplitude=1.0,
    )
)

# Add a probe to measure pressure
# - Located 75mm from the origin (50mm from source)
solver.add_probe(
    "downstream",
    position=(0.075, 0.05, 0.05),  # x=75mm, y=50mm, z=50mm (meters)
)

# Print simulation info
native = get_native_info()
print(f"Grid shape: {solver.grid.shape}")
print(f"Grid resolution: {solver.dx*1e3:.2f} mm")
print(f"Timestep: {solver.dt*1e6:.3f} us")
print(f"Native kernels: {solver.using_native} ({native['num_threads']} threads)")
print()

# Run the simulation
# Duration is in seconds (0.001s = 1ms); snapshots every 25 steps for the viewer
print("Running simulation...")
solver.run(duration=0.001, output_file="results.h5", snapshot_interval=25)
print("Simulation complete!")
print(f"Output saved to: results.h5")
```

### Step 2: Run the Simulation

```bash
python my_first_sim.py
```

**Expected output** (with the native kernels installed; a run without them reports `Native kernels: False (1 threads)`):

```
Grid shape: (100, 100, 100)
Grid resolution: 1.00 mm
Timestep: 1.599 us
Native kernels: True (4 threads)

Running simulation...
Simulation complete!
Output saved to: results.h5
```

**What just happened?**

1. A 100×100×100 grid was created (1 million cells)
2. A 40 kHz Gaussian pulse was injected at x=25mm
3. The wave propagated through the grid for 1ms of simulated time (626 timesteps of 1.6 µs)
4. Pressure fields were saved to `results.h5` every 25 timesteps (26 snapshots, about 76 MB)
5. The probe recorded pressure over time at x=75mm (626 samples)

### Step 3: Visualize the Results

#### Option A: Using the Web Visualizer

1. Make sure the viewer is running (`pnpm --filter strata-web dev` from the repository root)
2. Open http://localhost:5173/viewer in your browser
3. Drop `results.h5` on the upload area
4. Under **Voxel Display → Geometry**, click **Points** so the pressure field is drawn
5. Use the playback controls to scrub through time and watch the pulse propagate from the source to the probe

**Visualizer features:**
- **Playback controls**: Play, pause, scrub through time
- **Slice planes**: View XY, XZ, or YZ cross-sections
- **Colormaps**: Diverging (red/blue), magnitude, or viridis
- **Probe plots**: Time series and FFT of pressure data
- **Export**: Screenshots (PNG), animations (GIF), or data (CSV/JSON)

#### Option B: Using Python (Quick Analysis)

The HDF5 file holds the probe time series under `/probes/<name>` and the saved pressure fields under `/fields/pressure`:

```python
import h5py
import matplotlib.pyplot as plt
import numpy as np

with h5py.File("results.h5", "r") as f:
    shape = tuple(f["grid"].attrs["shape"])       # (100, 100, 100)
    resolution = f["grid"].attrs["resolution"]    # 0.001 m
    dt = f["simulation"].attrs["timestep"]        # 1.6e-6 s
    probe = f["probes/downstream"][:]             # one sample per timestep
    snapshot = f["fields/pressure"][4]            # frame 4 = step 100 (interval 25)

time_us = np.arange(len(probe)) * dt * 1e6
freq_khz = np.fft.rfftfreq(len(probe), dt) / 1e3

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
ax1.plot(time_us, probe)
ax1.set_xlabel("Time (us)")
ax1.set_ylabel("Pressure at probe (Pa)")
ax2.plot(freq_khz, np.abs(np.fft.rfft(probe)))
ax2.set_xlabel("Frequency (kHz)")
ax2.set_ylabel("|FFT|")
# Mid-plane through the source (x = 25 mm) and probe (x = 75 mm)
ax3.imshow(snapshot[:, shape[1] // 2, :].T, origin="lower", cmap="RdBu_r",
           extent=[0, shape[0], 0, shape[2]])
ax3.set_xlabel("x (mm)")
ax3.set_ylabel("z (mm)")
plt.tight_layout()
plt.savefig("probe_analysis.png", dpi=150)
plt.show()
```

## Understanding the Results

### Pressure Field Evolution

The simulation captured the propagation of the acoustic pulse. These are the saved snapshots at steps 50, 100 and 150 on the mid-plane through the source and probe:

![basic_pulse pressure field at steps 50, 100 and 150: red and blue rings expanding from the source at x = 25 mm towards the probe at x = 75 mm, reflecting off the rigid domain walls](images/basic-pulse-pressure-field.png)

- **Steps 0-50**: the pulse emerges from the source as a spherical wavefront (a red compression front and a blue rarefaction behind it)
- **Steps 50-100**: the wavefront reaches the probe, 50 mm away, and reflects off the near walls
- **Steps 100-150**: the reflected waves travel back through the domain and interfere

The figure was rendered with matplotlib from `fields/pressure` in `results.h5`, one frame per saved snapshot.

### Probe Data

The probe at x=75mm recorded the pressure at its position for every timestep:

![basic_pulse probe data: the time series shows a small direct arrival near 150 us followed by larger wall reflections; the spectrum peaks near 80 kHz](images/basic-pulse-probe-data.png)

- **First arrival**: about 150 µs (step 93), which matches 50 mm traveled at 343 m/s (146 µs)
- **Wall reflections**: the larger peaks after about 350 µs are reflections from the rigid domain walls; add a `PML` boundary to absorb them
- **Spectrum peak**: near 80 kHz; the source is a 40 kHz Gaussian pulse with an 80 kHz bandwidth, so its energy is spread over a wide band

### Boundary Effects

You may notice reflections from the edges of the domain. The simulation uses:

- **PML boundaries** (Perfectly Matched Layer) to absorb outgoing waves
- Some residual reflections are normal for short simulations
- Increase PML thickness or grid size to minimize reflections

## Next Steps

Now that you've run your first simulation, try these exercises:

### Exercise 1: Change the Source Frequency

Modify the `GaussianPulse` frequency to 100 kHz:

```python
solver.add_source(
    GaussianPulse(
        position=(0.025, 0.05, 0.05),
        frequency=100e3,  # 100 kHz instead of 40 kHz
    )
)
```

**Questions:**
- How does the wavelength change?
- Does the pulse arrive at the same time?
- How does the FFT spectrum change?

### Exercise 2: Add More Probes

Add probes at different distances:

```python
solver.add_probe("near", position=(0.035, 0.05, 0.05))    # 10mm from source
solver.add_probe("mid", position=(0.055, 0.05, 0.05))     # 30mm from source
solver.add_probe("far", position=(0.075, 0.05, 0.05))     # 50mm from source
```

**Questions:**
- How does the arrival time scale with distance?
- Can you measure the speed of sound from the time differences?
- How does the pulse amplitude decay with distance?

### Exercise 3: Explore Longer Simulations

Try increasing the simulation duration to observe more wave behavior:

```python
# Run for longer to see multiple reflections
solver.run(duration=0.005, output_file="results.h5")  # 5ms instead of 1ms
```

**Questions:**
- How many times does the wave traverse the domain?
- Do you see reflections from the boundaries?
- How does the PML boundary affect wave absorption?

### Exercise 4: Use Nonuniform Grids

Use a nonuniform grid to save memory while maintaining fine resolution near the source:

```python
from strata_fdtd import NonuniformGrid, FDTDSolver, GaussianPulse

# Fine resolution near center, coarser toward edges
grid = NonuniformGrid.from_stretch(
    shape=(100, 100, 100),
    base_resolution=1e-3,
    stretch_z=1.05,  # 5% growth per cell in z
    center_fine=True
)

# Create solver with nonuniform grid
solver = FDTDSolver(grid=grid)
solver.add_source(GaussianPulse(position=(0.025, 0.05, 0.05), frequency=40e3))
solver.add_probe("downstream", position=(0.075, 0.05, 0.05))
solver.run(duration=0.001, output_file="results.h5")
```

**Questions:**
- How much memory does this save compared to uniform grid?
- How does the CFL timestep change?
- Does the simulation still capture the physics correctly?

## Common Pitfalls

### Memory Errors

**Problem**: `MemoryError: Unable to allocate array`

**Solutions:**
- Reduce grid size (e.g., `shape=(50, 50, 50)` instead of `(100, 100, 100)`)
- Increase resolution (e.g., `resolution=2e-3` instead of `1e-3`)
- Use nonuniform grids to concentrate resolution where needed
- Close other applications to free RAM

### Slow Performance

**Problem**: Simulation takes too long (>5 minutes for small grids)

**Solutions:**
- Ensure native backend is installed: `pip install -e ".[native]"`
- Check backend: `print(solver.backend)` should show `"native"` not `"python"`
- Increase thread count: `solver.set_num_threads(8)` or set `OMP_NUM_THREADS=8`
- Reduce grid size or number of timesteps

### Unexpected Results

**Problem**: Waves behaving strangely, numerical instability

**Solutions:**
- Check CFL condition: `print(solver.dt)` - should be small (~1e-9 seconds)
- Ensure resolution is fine enough: wavelength should span at least 10 cells
  - Rule of thumb: `resolution < wavelength / 10 = c / (10 * frequency)`
  - For 40 kHz in air: `resolution < 343 / (10 * 40000) ≈ 0.86mm`
- Increase PML boundary thickness if seeing reflections
- Check that materials have realistic properties

## Further Reading

- **[Builder Mode Guide](builder-guide.md)** - Use the web interface to build simulations visually
- **[CLI Reference](cli-reference.md)** - Command-line tool for running simulations
- **[Viewer Mode Guide](viewer-guide.md)** - Advanced visualization techniques
- **[API Reference](api-reference.md)** - Complete Python API documentation
- **[Troubleshooting](troubleshooting.md)** - Solutions to common problems

## Example Gallery

Explore pre-built simulations in the `examples/` directory:

- `basic_pulse.py` - Simple Gaussian pulse (this tutorial)
- `pzt_transducer.py` - Piezoelectric transducer array
- `organ_pipes.py` - Helmholtz resonator array
- `nonuniform_grid.py` - Adaptive resolution example
- `materials_demo.py` - Different material properties

Run any example:

```bash
python examples/basic_pulse.py
```

## Getting Help

- **Documentation**: See [docs/](../) directory
- **Examples**: See [examples/](../examples/) directory
- **Issues**: [GitHub Issues](https://github.com/rjwalters/ml-audio-codecs/issues)
- **API Docs**: [api-reference.md](api-reference.md)

Happy simulating!
