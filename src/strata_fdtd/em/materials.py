"""Electromagnetic media for the Yee-grid solver.

A medium is a permittivity at infinite frequency, a permeability, an optional
conductivity and any number of relaxation (Debye) or resonance (Lorentz)
poles, the same pole expansion the acoustic materials use:

    eps(w) = eps_inf (1 + sum chi(w)) - i sigma / w

with the engineering time convention ``exp(+i w t)``, so a passive medium has a
negative imaginary permittivity and a negative imaginary refractive index.
``D = eps_inf E + P`` where ``P`` sums the pole responses; the solver
integrates the poles with the trapezoidal rule, an auxiliary differential
equation per pole as for acoustic materials in ``core/dispersion.py``.

Example:
    >>> from strata_fdtd.em import WATER
    >>> WATER.refractive_index(2e9 * 2 * np.pi)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

EPS_0 = 8.8541878128e-12
MU_0 = 1.25663706212e-6
C_0 = 1.0 / np.sqrt(EPS_0 * MU_0)
ETA_0 = np.sqrt(MU_0 / EPS_0)


class Pole(Protocol):
    """One term of the permittivity's frequency dependence."""

    delta_chi: float

    def susceptibility(self, omega) -> NDArray[np.complexfloating]: ...

    def blocks(self) -> tuple[NDArray[np.float64], list[float], list[float]]: ...


def _check_pole(pole, positive: tuple[str, ...], nonnegative: tuple[str, ...]) -> None:
    """Raise ValueError for a pole that is not finite or would add energy."""
    for name in positive + nonnegative:
        value = getattr(pole, name)
        strict = name in positive
        if not (np.isfinite(value) and (value > 0 if strict else value >= 0)):
            raise ValueError(
                f"{type(pole).__name__}: {name} must be finite and "
                f"{'> 0' if strict else '>= 0'}, got {value:g}; "
                "otherwise the pole could amplify the field"
            )


@dataclass(frozen=True)
class DebyePole:
    """Relaxation pole, chi(w) = delta_chi / (1 + i w tau), as in polar liquids."""

    delta_chi: float
    tau: float

    def __post_init__(self) -> None:
        _check_pole(self, positive=("tau",), nonnegative=("delta_chi",))

    def susceptibility(self, omega) -> NDArray[np.complexfloating]:
        return self.delta_chi / (1 + 1j * np.asarray(omega) * self.tau)

    def blocks(self) -> tuple[NDArray[np.float64], list[float], list[float]]:
        return np.array([[-1.0 / self.tau]]), [self.delta_chi / self.tau], [1.0]


@dataclass(frozen=True)
class LorentzPole:
    """Resonance pole, chi(w) = delta_chi w0^2 / (w0^2 - w^2 + i gamma w)."""

    delta_chi: float
    omega_0: float
    gamma: float

    def __post_init__(self) -> None:
        _check_pole(self, positive=("omega_0",), nonnegative=("delta_chi", "gamma"))

    def susceptibility(self, omega) -> NDArray[np.complexfloating]:
        omega = np.asarray(omega)
        return (
            self.delta_chi
            * self.omega_0**2
            / (self.omega_0**2 - omega**2 + 1j * self.gamma * omega)
        )

    def blocks(self) -> tuple[NDArray[np.float64], list[float], list[float]]:
        return (
            np.array([[0.0, 1.0], [-self.omega_0**2, -self.gamma]]),
            [
                0.0,
                self.delta_chi * self.omega_0**2,
            ],
            [1.0, 0.0],
        )


@dataclass(frozen=True)
class Dielectric:
    """A linear, isotropic, non-magnetic-dispersive medium.

    Args:
        name: Human-readable name
        eps_r: Relative permittivity at infinite frequency
        mu_r: Relative permeability (frequency independent)
        sigma: Conductivity in S/m
        poles: Debye and Lorentz poles of the permittivity

    A pole with a negative ``delta_chi`` or a negative conductivity would add
    energy to the field and is refused.
    """

    name: str = "dielectric"
    eps_r: float = 1.0
    mu_r: float = 1.0
    sigma: float = 0.0
    poles: tuple[Pole, ...] = ()

    def __post_init__(self) -> None:
        if not np.isfinite([self.eps_r, self.mu_r, self.sigma]).all():
            raise ValueError(f"Medium '{self.name}': eps_r, mu_r and sigma must be finite")
        if self.eps_r <= 0 or self.mu_r <= 0:
            raise ValueError(f"Medium '{self.name}': eps_r and mu_r must be positive")
        if self.sigma < 0:
            raise ValueError(f"Medium '{self.name}': conductivity must be >= 0")
        for pole in self.poles:
            if pole.delta_chi < 0:
                raise ValueError(
                    f"Medium '{self.name}': poles need delta_chi >= 0, got {pole.delta_chi:g}; "
                    "it would amplify the field"
                )

    @property
    def eps_inf(self) -> float:
        """Permittivity at infinite frequency in F/m."""
        return self.eps_r * EPS_0

    @property
    def mu(self) -> float:
        """Permeability in H/m."""
        return self.mu_r * MU_0

    @property
    def is_dispersive(self) -> bool:
        """Whether the medium needs auxiliary equations."""
        return bool(self.poles) or self.sigma > 0

    @property
    def speed(self) -> float:
        """Speed of light at infinite frequency in m/s."""
        return 1.0 / np.sqrt(self.eps_inf * self.mu)

    @property
    def impedance(self) -> float:
        """Wave impedance at infinite frequency in ohms."""
        return np.sqrt(self.mu / self.eps_inf)

    def susceptibility(self, omega) -> NDArray[np.complexfloating]:
        """Sum of the pole susceptibilities at angular frequency ``omega``."""
        result = np.zeros_like(np.asarray(omega, dtype=complex))
        for pole in self.poles:
            result = result + pole.susceptibility(omega)
        return result

    def permittivity(
        self, omega: float | NDArray[np.floating]
    ) -> complex | NDArray[np.complexfloating]:
        """Complex permittivity in F/m at angular frequency ``omega``.

        The imaginary part is negative for a passive medium.
        """
        omega = np.asarray(omega, dtype=complex)
        result = self.eps_inf * (1 + self.susceptibility(omega))
        if self.sigma:
            conduction = np.where(omega != 0, -1j * self.sigma / np.where(omega != 0, omega, 1), 0)
            result = result + conduction
        return result

    def refractive_index(
        self, omega: float | NDArray[np.floating]
    ) -> complex | NDArray[np.complexfloating]:
        """Complex refractive index, with the sign convention Im n <= 0 for loss."""
        return np.sqrt(self.permittivity(omega) * self.mu / (EPS_0 * MU_0))


VACUUM = Dielectric("vacuum")
FUSED_SILICA = Dielectric("fused silica", eps_r=2.1)
FR4 = Dielectric("FR4", eps_r=4.4)
SILICON = Dielectric("silicon", eps_r=11.7)
WATER = Dielectric("water", eps_r=5.2, poles=(DebyePole(78.4 / 5.2 - 1, 8.27e-12),))


def ade_system(material: Dielectric, dt: float):
    """Matrices of the trapezoidal rule for the pole states of ``material``.

    The states x (one per Debye pole, two per Lorentz pole and one for the
    conductivity) follow ``x' = A x + b D`` and ``E = (D - C x) / eps_inf``,
    where ``A = blockdiag(A0) - b C`` makes every pole respond to the field
    ``E = (D - sum P) / eps_inf``. With D linear over a step, ``x+ = M x +
    N (D + D+)/2``. Returns ``(M, N, C)``, or ``(None, None, None)`` for a
    medium without relaxation.
    """
    blocks, inputs, pick = [], [], []
    for pole in material.poles:
        block, vector, selector = pole.blocks()
        blocks.append(block)
        inputs.append(vector)
        pick.extend(selector)
    if material.sigma > 0:
        blocks.append(np.zeros((1, 1)))
        inputs.append([material.sigma / material.eps_inf])
        pick.append(1.0)
    if not blocks:
        return None, None, None

    n = sum(len(vector) for vector in inputs)
    diagonal = np.zeros((n, n))
    offset = 0
    for block, vector in zip(blocks, inputs, strict=True):
        size = len(vector)
        diagonal[offset : offset + size, offset : offset + size] = block
        offset += size
    vector = np.concatenate(inputs)
    selector = np.array(pick)
    A = diagonal - np.outer(vector, selector)
    half = np.linalg.inv(np.eye(n) - dt / 2 * A)
    return half @ (np.eye(n) + dt / 2 * A), half @ (dt * vector), selector
