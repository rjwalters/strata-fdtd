"""Electric current density sources for the Yee-grid solver.

A source adds ``-J`` to the displacement update, so it radiates whatever else
is in the grid and never reflects what arrives at it. The waveform is any
callable of time returning a current density in A/m^2; ``GaussianPulse``
and ``RampedSine`` are provided.

Example:
    >>> from strata_fdtd.em import CurrentSheet, GaussianPulse
    >>> solver.add_source(CurrentSheet("z", "x", 10e-3, GaussianPulse(10e9)))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .solver import EMFDTDSolver

_COMPONENTS = {"x": 0, "y": 1, "z": 2}


def _off_conductor(solver: EMFDTDSolver, component: int) -> NDArray[np.bool_]:
    """Where an E component is free, i.e. not tangential on a conducting face."""
    free = np.zeros(solver.shape, bool)
    free[solver._e_interior[component]] = True
    return free


@dataclass(frozen=True)
class GaussianPulse:
    """Gaussian-modulated sine, the pulse the acoustic solver uses.

    Args:
        frequency: Centre frequency in Hz
        bandwidth: Spectral width in Hz (default 2 x frequency, a pulse about
            one cycle long)
        amplitude: Peak current density in A/m^2
    """

    frequency: float
    bandwidth: float | None = None
    amplitude: float = 1.0

    def __call__(self, t: float | NDArray[np.floating]) -> NDArray[np.floating]:
        sigma = 1.0 / (np.pi * (self.bandwidth or 2.0 * self.frequency))
        t0 = 4.0 * sigma
        t = np.asarray(t, dtype=float) - t0
        return (
            self.amplitude
            * np.exp(-(t**2) / (2 * sigma**2))
            * np.sin(2 * np.pi * self.frequency * t)
        )


@dataclass(frozen=True)
class RampedSine:
    """Continuous wave switched on smoothly over ``ramp`` seconds."""

    frequency: float
    ramp: float
    amplitude: float = 1.0

    def __call__(self, t: float | NDArray[np.floating]) -> NDArray[np.floating]:
        t = np.asarray(t, dtype=float)
        envelope = np.where(t < self.ramp, 0.5 * (1 - np.cos(np.pi * t / self.ramp)), 1.0)
        return self.amplitude * envelope * np.sin(2 * np.pi * self.frequency * t)


@dataclass
class ElectricDipole:
    """Current density at one Yee location of an electric field component.

    A point dipole in 3D, an infinite line current in 2D and a sheet in 1D.

    Args:
        component: Field component ('x', 'y' or 'z') the current flows along
        position: Where, in metres; one to three values, missing ones are 0
        waveform: Current density against time
    """

    component: str
    position: tuple[float, ...]
    waveform: Callable

    def bind(self, solver: EMFDTDSolver) -> None:
        self._component = _COMPONENTS[self.component]
        self._cell = solver.cell(self.position)
        self._driven = bool(_off_conductor(solver, self._component)[self._cell])

    def inject(self, solver: EMFDTDSolver, value: float) -> None:
        if self._driven:
            solver.D[self._component][self._cell] -= value


@dataclass
class CurrentSheet:
    """Current density on the plane ``axis`` = ``position``, flowing along
    ``component`` (which must differ from ``axis``).

    Uniform, it launches a plane wave both ways in 1D and 2D. With ``width``
    the current falls off as a Gaussian of that half-width in metres, which
    launches a beam along ``axis`` in 2D and 3D.
    """

    component: str
    axis: str
    position: float
    waveform: Callable
    width: float | None = None

    def bind(self, solver: EMFDTDSolver) -> None:
        if self.axis == self.component:
            raise ValueError("A sheet's current must flow across its normal")
        self._component = _COMPONENTS[self.component]
        a = _COMPONENTS[self.axis]
        point = [0.0, 0.0, 0.0]
        point[a] = self.position
        i = solver.cell(tuple(point))[a]
        self._sheet = tuple(i if b == a else slice(None) for b in range(3))
        self._profile = np.ones(solver.shape)
        if self.width is not None:
            distance = np.zeros(solver.shape)
            for b in range(3):
                if b != a:
                    along = (np.arange(solver.shape[b]) + 0.5) * solver.dx
                    offset = along - along[solver.shape[b] // 2]
                    distance += (offset**2).reshape([-1 if d == b else 1 for d in range(3)])
            self._profile = np.exp(-distance / self.width**2)
        self._profile = (self._profile * _off_conductor(solver, self._component))[self._sheet]

    def inject(self, solver: EMFDTDSolver, value: float) -> None:
        solver.D[self._component][self._sheet] -= value * self._profile
