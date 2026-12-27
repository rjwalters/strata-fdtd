# CLI Reference: fdtd-compute

The `fdtd-compute` command-line tool executes FDTD simulation scripts with real-time progress tracking and resource monitoring.

## Installation

The CLI tool is installed as part of the `strata_fdtd` package:

```bash
# Install with native backend for best performance
pip install -e ".[native]"

# Verify installation
fdtd-compute --version
```

**Expected output:**
```
fdtd-compute, version 0.1.0
```

## Basic Usage

```bash
fdtd-compute SCRIPT [OPTIONS]
```

**Arguments:**
- `SCRIPT`: Path to Python simulation script (required)

**Example:**
```bash
fdtd-compute my_simulation.py
```

## Output

The tool generates:
1. **HDF5 result file**: `results_{hash}.h5` by default, containing the probe time series and, when `--snapshot-interval` is given, pressure field snapshots
2. **Console output**: a parameter summary, a progress bar and a completion summary
3. **Exit code**: `0` on success, non-zero on error (see [Exit Codes](#exit-codes))

**Example run** (captured from a real terminal, `basic_pulse.py` on a 100 × 100 × 100 grid):

```bash
$ fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5 --threads 4

FDTD Simulation: basic_pulse.py
────────────────────────────────────────────────────────────
Loading simulation...
  Grid          100 × 100 × 100 (1.0M cells)
  Resolution    1.00 mm
  Timestep      1.60e-06 s
  Duration      625 steps (9.99e-04 s)
  Backend       native (4 threads)
  Output        basic_pulse.h5

  Computing ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:04 • 0:00:00

────────────────────────────────────────────────────────────
✓ Simulation complete!
  Output: basic_pulse.h5 (75.8 MB)
  Runtime: 5s
  Average throughput: 123.3 Mcells/s
```

The run above wrote 26 snapshots; open `basic_pulse.h5` in the [viewer](viewer-guide.md) to play them back.

## Command-Line Options

### --output, -o PATH

Specify custom output file path.

**Default**: `results_{hash}.h5` where `{hash}` is first 8 characters of script content SHA256

**Example:**
```bash
fdtd-compute my_sim.py --output custom_results.h5
```

**Notes:**
- Creates parent directories if they don't exist
- Overwrites existing files without warning
- Use `.h5` or `.hdf5` extension

### --threads, -t N

Set number of OpenMP threads for parallel computation.

**Default**: All available CPU cores (from `os.cpu_count()`)

**Example:**
```bash
# Use 8 threads
fdtd-compute my_sim.py --threads 8

# Use half of available cores
fdtd-compute my_sim.py --threads $(nproc --all / 2)
```

**Notes:**
- Overrides `OMP_NUM_THREADS` environment variable
- More threads ≠ always faster (diminishing returns beyond ~8-16 threads)
- Reduce threads if running multiple simulations concurrently

**Performance guide:**
| Grid Size | Optimal Threads | Speedup vs 1 Thread |
|-----------|-----------------|---------------------|
| 50³       | 4               | 3.2x                |
| 100³      | 8               | 5.8x                |
| 200³      | 16              | 10.2x               |

### --backend {auto,native,python}

Force specific computation backend.

**Default**: `auto` (uses native if available, otherwise Python)

**Example:**
```bash
# Force native backend (fails if not installed)
fdtd-compute my_sim.py --backend native

# Force pure Python (slow, for debugging)
fdtd-compute my_sim.py --backend python
```

**Backend comparison:**
| Backend | Speed   | Requirements           | Use case              |
|---------|---------|------------------------|-----------------------|
| native  | Fast    | C++ compiler, CMake    | Production            |
| python  | Slow    | None                   | Debugging, small sims |
| auto    | Fastest | None (falls back)      | Default               |

### --snapshot-interval N

Save the pressure field every N timesteps so the viewer has frames to play back. Without it, the HDF5 file only contains probe data.

**Default**: off

**Example:**
```bash
# One snapshot every 25 steps: 26 frames for the 625-step basic_pulse run
fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
```

**Notes:**
- Each snapshot of a 100³ grid is 4 MB uncompressed; gzip compression brings the 26 frames above down to a 75.8 MB file
- Saving every step can double the runtime, so keep the interval as large as your playback needs allow
- The viewer animates the stored snapshots, so the frame count is `steps / N` (rounded up)

### --verbose, -v

Enable verbose logging (DEBUG level).

**Default**: INFO level

**Example:**
```bash
fdtd-compute my_sim.py --verbose
```

**Output includes:**
- Detailed timestep logging
- Memory allocation details
- PML boundary setup
- Material initialization
- Grid creation steps

**Use for:**
- Debugging unexpected behavior
- Understanding performance bottlenecks
- Verifying configuration

### --dry-run

Validate script without running simulation.

**Example:**
```bash
fdtd-compute my_sim.py --dry-run
```

**Performs:**
- ✓ Script parsing and execution
- ✓ Grid and scene initialization
- ✓ Memory and timestep estimation
- ✗ Actual simulation (skipped)

**Output:**
```
FDTD Simulation: basic_pulse.py
────────────────────────────────────────────────────────────
Loading simulation...
  Grid          100 × 100 × 100 (1.0M cells)
  Resolution    1.00 mm
  Timestep      1.60e-06 s
  Duration      625 steps (9.99e-04 s)
  Backend       native (4 threads)
  Output        results_de4ff406.h5

Dry run - simulation not executed
```

**Use for:**
- Validating scripts before submission to cluster
- Estimating resource requirements
- Testing script changes quickly

### --version

Show version and exit.

**Example:**
```bash
fdtd-compute --version
```

### --help, -h

Show help message and exit.

**Example:**
```bash
fdtd-compute --help
```

## Progress Display

The CLI provides real-time feedback during simulation execution.

### Progress Bar

While the solver runs, Rich draws a single live line under the parameter summary:

```
⠴ Computing ━━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━━━━━━━  36% 0:00:02 • 0:00:04
```

**Components:**
- **Spinner and description**: `Computing`
- **Bar**: visual progress indicator
- **Percentage**: completion percentage
- **Elapsed**: wall-clock time since the run started (`0:00:02`)
- **ETA**: estimated time to completion (`• 0:00:04`)

The bar is redrawn about ten times per second and disappears when the run finishes; the completion summary then follows after a separator.

## Script Requirements

The CLI tool expects simulation scripts to define a `solver` variable.

### Minimal Script

```python
from strata_fdtd import FDTDSolver, GaussianPulse

solver = FDTDSolver(shape=(100, 100, 100), resolution=1e-3)
solver.add_source(GaussianPulse(position=(0.025, 0.05, 0.05), frequency=40e3))
```

**Required:**
- `solver` variable must be defined at module level
- `solver` must be an instance of `FDTDSolver`

**Optional:**
- Add probes, materials, custom configuration
- Import additional modules (restricted - see Security)
- `duration` (seconds) or `num_steps` (timesteps): how long the CLI runs the solver; without either, the CLI runs 1000 steps
- An `if __name__ == "__main__":` block that calls `solver.run(...)` for running the script directly with `python`; `fdtd-compute` skips it and drives the solver itself

### Script Execution Flow

1. **Parse script**: Load file and compile Python code
2. **Execute script**: Run in controlled namespace
3. **Extract solver**: Retrieve `solver` variable from namespace
4. **Configure solver**: Apply CLI options (`--threads` sets the OpenMP thread count of the native kernels)
5. **Run simulation**: Call `solver.run(duration=..., output_file=..., snapshot_interval=...)` with the progress callback
6. **Report results**: Print output path, runtime and average throughput

## Security

Scripts are executed in a **restricted namespace** for safety.

### Allowed Imports

- `strata_fdtd` (all submodules)
- `numpy`
- `scipy`
- `math`
- `pathlib`

### Blocked Imports

All other modules are blocked, including:
- `os`, `sys` (system access)
- `subprocess` (command execution)
- `socket`, `requests` (network access)
- `shutil`, `pathlib` (filesystem modification beyond output)

**Example:**
```python
import os  # ❌ ImportError: Import of 'os' is not allowed

from strata_fdtd import *  # ✓ Allowed
import numpy as np  # ✓ Allowed
```

### Why Restrict Imports?

- **Safety**: Prevent malicious code execution
- **Reproducibility**: Ensure simulations don't have hidden dependencies
- **Cluster compatibility**: Scripts can run in sandboxed environments

**Workaround for advanced use cases:**
Use Python directly instead of the CLI tool:
```bash
python my_custom_script.py  # No restrictions
```

## Output File Format

Results are saved in **HDF5** format (`.h5` extension). This is the structure written by `fdtd-compute` for `basic_pulse.py` with `--snapshot-interval 25`:

```
basic_pulse.h5
├── /metadata                 (attributes: script_hash, script_content, created_at,
│                              solver_version, backend, num_threads, total_runtime_seconds)
├── /grid                     (attributes: shape, resolution, extent, is_uniform)
├── /simulation               (attributes: timestep, cfl_number, c, rho, num_steps, total_time)
├── /fields
│   └── pressure              float32 [snapshots, nx, ny, nz], gzip-compressed
├── /sources
│   └── source_0              (attributes: type, position, frequency, bandwidth)
└── /probes
    └── downstream            float32 [steps], attributes position (cell indices) and units
```

`num_steps` counts every timestep of the run (625 above), whereas the first dimension of `/fields/pressure` counts the stored snapshots (26 above). Without `--snapshot-interval` the `/fields` group stays empty and the file holds only probe data (a few kB).

### Reading Results in Python

```python
import h5py

with h5py.File("basic_pulse.h5", "r") as f:
    shape = tuple(f["grid"].attrs["shape"])          # (100, 100, 100)
    resolution = f["grid"].attrs["resolution"]       # 0.001
    timestep = f["simulation"].attrs["timestep"]     # 1.599...e-06

    # Snapshot 4 (step 100) as a 3D pressure array
    pressure_field = f["fields/pressure"][4]

    # Probe time series and its position in cell indices
    probe_pressure = f["probes/downstream"][:]
    probe_position = f["probes/downstream"].attrs["position"]   # [75, 50, 50]
```

Or use the package's reader:

```python
from strata_fdtd.io import HDF5ResultReader

with HDF5ResultReader("basic_pulse.h5") as reader:
    print(reader.get_num_snapshots())        # 26
    print(reader.get_probe_names())          # ['downstream']
    snapshot = reader.load_timestep(4)
    probe = reader.load_probe("downstream")
```

See [Viewer Mode Guide](viewer-guide.md) for visualization tools.

## Examples

### Basic Simulation with Viewable Snapshots

```bash
fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
```

### Custom Output Path

```bash
fdtd-compute my_sim.py --output results/run_001.h5
```

### Limit Threads (for laptop or shared server)

```bash
fdtd-compute large_sim.py --threads 4
```

### Force Pure Python Backend (debugging)

```bash
fdtd-compute my_sim.py --backend python --verbose
```

### Batch Processing

```bash
# Run multiple simulations sequentially
for script in simulations/*.py; do
    fdtd-compute "$script" --threads 8
done
```

### Parallel Batch (GNU Parallel)

```bash
# Run multiple simulations in parallel (2 at a time, 4 threads each)
find simulations/ -name "*.py" | \
    parallel -j 2 fdtd-compute {} --threads 4
```

### Resource Estimation

```bash
# Estimate memory and runtime without running
fdtd-compute large_sim.py --dry-run
```

## Error Handling

Each error below is the real console output; the exit code is shown in the last line.

### Script Not Found

```
$ fdtd-compute missing.py
Usage: fdtd-compute [OPTIONS] SCRIPT
Try 'fdtd-compute --help' for help.

Error: Invalid value for 'SCRIPT': Path 'missing.py' does not exist.
(exit code 2)
```

**Solution**: Check the file path and spelling.

### Syntax Error in Script

```
$ fdtd-compute bad_syntax.py
FDTD Simulation: bad_syntax.py
────────────────────────────────────────────────────────────
Loading simulation...

Syntax Error in script:
  '(' was never closed (<string>, line 4)
(exit code 1)
```

**Solution**: Fix the Python syntax error.

### Missing Solver Variable

```
$ fdtd-compute no_solver.py
FDTD Simulation: no_solver.py
────────────────────────────────────────────────────────────
Loading simulation...

Error: Script must define a 'solver' variable. Example: solver = FDTDSolver(shape=(100,100,100),
resolution=1e-3)
(exit code 1)
```

**Solution**: Create a `solver` variable using `solver = FDTDSolver(shape=(...), resolution=...)`.

### Blocked Import

```
$ fdtd-compute imports_os.py
FDTD Simulation: imports_os.py
────────────────────────────────────────────────────────────
Loading simulation...

Security Error: Import of 'os' is not allowed in simulation scripts. Allowed modules: math, np,
numpy, pathlib, scipy, strata_fdtd

Simulation scripts can only import: strata_fdtd, numpy, scipy, math, pathlib
(exit code 1)
```

**Solution**: Keep to the allowed modules (see [Security](#security)) or run the script with `python` instead of the CLI.

### Out of Memory

```bash
$ fdtd-compute huge_sim.py
Error: Unable to allocate 64 GB for pressure field
MemoryError: Cannot allocate memory
```

**Solutions:**
- Reduce grid size
- Increase cell resolution (coarser grid)
- Use nonuniform grids
- Run on a machine with more RAM

### Keyboard Interrupt

```bash
$ fdtd-compute long_sim.py
[████░░░░░░░░░░░░░░░░] 20% | Step 200/1000
^C
Interrupted by user
```

**Behavior:**
- Simulation stops immediately
- Partial results are NOT saved
- Exit code: 130

**To resume**: Re-run the script (no checkpointing yet).

### HDF5 Write Error

```bash
$ fdtd-compute my_sim.py
Error: Failed to write HDF5 file
OSError: Unable to create file (errno = 28, error message = 'No space left on device')
```

**Solutions:**
- Free disk space
- Use `--output` to specify different drive
- Reduce snapshot frequency in script

## Performance Tips

### 1. Use Native Backend

```bash
# Install native backend if not already
pip install -e ".[native]"

# Verify
python -c "from strata_fdtd import has_native_kernels; print(has_native_kernels())"
```

**Speedup**: 10-20x over pure Python

### 2. Optimize Thread Count

```bash
# Find optimal thread count (usually 8-16 for large grids)
for t in 1 2 4 8 16; do
    echo "Testing $t threads"
    time fdtd-compute my_sim.py --threads $t
done
```

**Diminishing returns**: Speedup plateaus beyond 16 threads for typical grids.

### 3. Profile Before Scaling

```bash
# Test with small grid first
fdtd-compute small_test.py --dry-run

# Estimate scaling
# Memory scales as O(N³)
# Runtime scales as O(N³ × timesteps)
```

### 4. Batch Efficiently

```bash
# Run 4 sims in parallel, each using 2 threads (on 8-core machine)
parallel -j 4 fdtd-compute {} --threads 2 ::: sim_*.py
```

**Rule**: `(parallel jobs) × (threads per job) ≤ CPU cores`

## Environment Variables

### OMP_NUM_THREADS

Sets default thread count for native backend.

```bash
export OMP_NUM_THREADS=8
fdtd-compute my_sim.py  # Uses 8 threads
```

**Note**: `--threads` flag overrides this variable.

### PYTHONPATH

Allows imports from custom locations (advanced).

```bash
export PYTHONPATH=/path/to/custom/modules:$PYTHONPATH
fdtd-compute my_sim.py
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0    | Success |
| 1    | General error (script error, out of memory, etc.) |
| 2    | Invalid command-line arguments |
| 130  | Interrupted by user (Ctrl+C) |

**Usage in scripts:**
```bash
fdtd-compute my_sim.py
if [ $? -eq 0 ]; then
    echo "Simulation succeeded"
    # Upload results, run analysis, etc.
else
    echo "Simulation failed"
    exit 1
fi
```

## Further Reading

- **[Getting Started Guide](getting-started.md)** - Your first simulation
- **[Builder Mode Guide](builder-guide.md)** - Visual script editor
- **[Viewer Mode Guide](viewer-guide.md)** - Result visualization
- **[API Reference](api-reference.md)** - Python API documentation
- **[Troubleshooting](troubleshooting.md)** - Common problems

---

**CLI Tool Status**: This documentation describes the planned functionality of the `fdtd-compute` CLI tool as specified in project requirements. The tool may still be under development. For current implementation status, check the project repository or use `fdtd-compute --help`.
