"""
Strata FDTD - FDTD acoustic simulation toolchain.

Main exports:
- FDTDSolver: Core 3D acoustic FDTD solver
- GPUFDTDSolver: GPU-accelerated solver
- GaussianPulse: Point/plane acoustic source
- AudioFileWaveform: Audio file source waveform
- MembraneSource: Spatially-distributed source with modal patterns
- Crossover, ThreeWayCrossover: Multi-driver crossover filters
- DelayedWaveform: Time alignment for drivers
- ParametricEQ: Frequency response shaping
- PML: Absorbing boundary
- Materials: Acoustic material library
- em: Electromagnetic Yee-grid solver (``strata_fdtd.em``) for 1D, 2D and 3D
"""

# Prevent macOS duplicate libomp abort when both native OpenMP _kernels and PyTorch are installed
import os as _os
import sys as _sys

if _sys.platform == "darwin":
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Re-export common analysis functions
from strata_fdtd.analysis import (
    FarFieldSurface,
    apply_weighting,
    calculate_leq,
    calculate_spl,
)
from strata_fdtd.boundaries import PML, RadiationImpedance, RigidBoundary
from strata_fdtd.core.grid import NonuniformGrid, UniformGrid
from strata_fdtd.core.solver import (
    POLAR_PATTERNS,
    CircularMembraneSource,
    FDTDSolver,
    GaussianPulse,
    MembraneSource,
    Microphone,
    Probe,
    RectangularMembraneSource,
    has_native_kernels,
)
from strata_fdtd.core.solver_gpu import (
    BatchedGPUFDTDSolver,
    GPUFDTDSolver,
    has_gpu_support,
)
from strata_fdtd.core.waveforms import AudioFileWaveform
from strata_fdtd.dsp import (
    Crossover,
    DelayedWaveform,
    FilteredWaveform,
    ParametricEQ,
    ThreeWayCrossover,
)

# Re-export common geometry classes for convenience
from strata_fdtd.geometry import (
    Box,
    Cone,
    Cylinder,
    Difference,
    HelmholtzResonator,
    Horn,
    Intersection,
    LoudspeakerEnclosure,
    Rotate,
    Scale,
    SDFPrimitive,
    SmoothDifference,
    SmoothIntersection,
    SmoothUnion,
    Sphere,
    Translate,
    TriangleMesh,
    Union,
    voxelize_solids,
)

# Submodules for more specific imports
from . import analysis, drivers, dsp, em, geometry, io, manufacturing, materials
from .drivers import CoupledDriver, DriverParameters, gaussian_voltage

__version__ = "0.1.0"

__all__ = [
    # Core solver
    "FDTDSolver",
    "GPUFDTDSolver",
    "BatchedGPUFDTDSolver",
    "GaussianPulse",
    "AudioFileWaveform",
    "MembraneSource",
    "CircularMembraneSource",
    "RectangularMembraneSource",
    "Probe",
    "Microphone",
    "POLAR_PATTERNS",
    "UniformGrid",
    "NonuniformGrid",
    "PML",
    "RigidBoundary",
    "RadiationImpedance",
    "has_native_kernels",
    "has_gpu_support",
    # DSP
    "Crossover",
    "ThreeWayCrossover",
    "FilteredWaveform",
    "DelayedWaveform",
    "ParametricEQ",
    # Geometry
    "Box",
    "Sphere",
    "Cylinder",
    "Cone",
    "Horn",
    "Union",
    "Intersection",
    "Difference",
    "SmoothUnion",
    "SmoothIntersection",
    "SmoothDifference",
    "Translate",
    "Rotate",
    "Scale",
    "SDFPrimitive",
    "TriangleMesh",
    "voxelize_solids",
    "LoudspeakerEnclosure",
    "HelmholtzResonator",
    # Drivers
    "DriverParameters",
    "CoupledDriver",
    "gaussian_voltage",
    # Analysis
    "FarFieldSurface",
    "apply_weighting",
    "calculate_spl",
    "calculate_leq",
    # Submodules
    "materials",
    "geometry",
    "manufacturing",
    "io",
    "analysis",
    "drivers",
    "dsp",
    "em",
]
