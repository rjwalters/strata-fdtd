"""Electromagnetic FDTD (Yee grid) alongside the acoustic solver.

Main exports:
- EMFDTDSolver: Maxwell's equations in 1D, 2D and 3D on a uniform Yee grid
- EMPML: Convolutional perfectly matched layer
- Dielectric and the pole classes: lossless, conducting and dispersive media
- ElectricDipole, CurrentSheet: electric current density sources
- PlaneWave: total-field/scattered-field plane wave
- GaussianPulse, RampedSine: source waveforms

Example:
    >>> from strata_fdtd.em import EMFDTDSolver, EMPML, CurrentSheet, GaussianPulse
    >>> solver = EMFDTDSolver(shape=(200, 1, 1), resolution=1e-3)
    >>> solver.add_boundary(EMPML())
    >>> solver.add_source(CurrentSheet("z", "x", 100e-3, GaussianPulse(10e9)))
"""

from strata_fdtd.em.analytic import (
    cylinder_scattering,
    fresnel_coefficients,
    numerical_wavenumber,
    slab_coefficients,
)
from strata_fdtd.em.boundaries import EMPML
from strata_fdtd.em.materials import (
    C_0,
    EPS_0,
    ETA_0,
    FR4,
    FUSED_SILICA,
    MU_0,
    SILICON,
    VACUUM,
    WATER,
    DebyePole,
    Dielectric,
    LorentzPole,
)
from strata_fdtd.em.solver import EMFDTDSolver, Probe
from strata_fdtd.em.sources import (
    CurrentSheet,
    ElectricDipole,
    GaussianPulse,
    PlaneWave,
    RampedSine,
)

__all__ = [
    "EMFDTDSolver",
    "EMPML",
    "Probe",
    "Dielectric",
    "DebyePole",
    "LorentzPole",
    "VACUUM",
    "FUSED_SILICA",
    "FR4",
    "SILICON",
    "WATER",
    "ElectricDipole",
    "CurrentSheet",
    "PlaneWave",
    "GaussianPulse",
    "RampedSine",
    "cylinder_scattering",
    "fresnel_coefficients",
    "slab_coefficients",
    "numerical_wavenumber",
    "EPS_0",
    "MU_0",
    "C_0",
    "ETA_0",
]
