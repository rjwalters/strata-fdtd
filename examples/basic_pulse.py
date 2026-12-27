"""
Example: Basic Gaussian Pulse
==============================
A simple Gaussian pulse propagating through air in a 100mm cube.
This demonstrates the fundamental FDTD workflow: grid creation,
source/probe placement, and simulation execution.

Expected runtime: a few seconds on modern hardware (with native backend)
Output: results.h5 (pressure snapshots and probe data)

Grid: 100 × 100 × 100 cells @ 1mm resolution
Domain: 100mm × 100mm × 100mm
Source: 40 kHz Gaussian pulse at x=25mm
Probe: Pressure measurement at x=75mm

Run it directly:

    python examples/basic_pulse.py

Or through the CLI, which adds a progress bar and lets you choose how often
pressure snapshots are saved:

    fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
"""

from pathlib import Path

from strata_fdtd import (
    FDTDSolver,
    GaussianPulse,
)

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

# Simulated time in seconds (1ms). fdtd-compute reads this variable and runs
# the solver for exactly this long.
duration = 0.001

# How often (in timesteps) the pressure field is saved to the HDF5 file.
# Without snapshots there is nothing to look at in the Viewer.
snapshot_interval = 25

output_file = "results.h5"

if __name__ == "__main__":
    print("=" * 60)
    print("FDTD Simulation: Basic Gaussian Pulse")
    print("=" * 60)
    print(f"Grid shape: {solver.grid.shape}")
    print(f"Grid resolution: {solver.dx*1e3:.2f} mm")
    print(f"Domain extent: {solver.grid.physical_extent()[0]*1e3:.1f} mm cube")
    print(f"Timestep: {solver.dt*1e6:.3f} µs")
    print(f"Total duration: {duration*1e3:.1f} ms")
    print(f"Using native backend: {solver.using_native}")
    print("=" * 60)
    print()

    print("Running simulation...")
    solver.run(
        duration=duration,
        output_file=output_file,
        snapshot_interval=snapshot_interval,
    )

    print()
    print("=" * 60)
    print("✓ Simulation complete!")
    print("=" * 60)
    print(f"Output saved to: {output_file}")
    print(f"File size: {Path(output_file).stat().st_size / 1e6:.1f} MB")
    print()
    print("Next steps:")
    print("1. Start the web viewer: cd strata-web && pnpm dev")
    print("2. Open http://localhost:5173/viewer and upload results.h5")
    print("3. Scrub through time to see wave propagation")
    print("4. Analyze probe data (time series and FFT)")
    print()
    print("Or analyze in Python:")
    print("  python")
    print("  >>> import numpy as np")
    print("  >>> from strata_fdtd.io import HDF5ResultReader")
    print("  >>> with HDF5ResultReader('results.h5') as reader:")
    print("  ...     pressure = reader.load_probe('downstream')")
    print("  ...     dt = reader.get_metadata()['simulation']['timestep']")
    print("  ...     time = np.arange(len(pressure)) * dt")
