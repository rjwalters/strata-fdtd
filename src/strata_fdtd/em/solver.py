"""Yee-grid FDTD for Maxwell's equations in one, two and three dimensions.

Fields live on the staggered Yee cell, in SI units, with ``E[c][i, j, k]``
and ``H[c][i, j, k]`` stored in arrays of shape (3, nx, ny, nz):

    Ex at (i+1/2, j, k) dx      Hx at (i, j+1/2, k+1/2) dx
    Ey at (i, j+1/2, k) dx      Hy at (i+1/2, j, k+1/2) dx
    Ez at (i, j, k+1/2) dx      Hz at (i+1/2, j+1/2, k) dx

An axis one cell wide carries no derivative, so the same update is a 1D
solver on ``(nx, 1, 1)`` (Ez with Hy, or Ey with Hz) and a 2D solver on
``(nx, ny, 1)`` (TMz: Ez, Hx, Hy; TEz: Ex, Ey, Hz; the two do not couple).
The outer faces are a perfect conductor unless an ``EMPML`` is added.

Leapfrog update, with D the electric displacement:

    H^{n+1/2} = H^{n-1/2} - (dt / mu) curl E^n
    D^{n+1}  = D^n + dt (curl H^{n+1/2} - J^{n+1/2})
    E^{n+1}  = (D^{n+1} - P^{n+1}) / eps_inf

where P sums the pole responses of the medium, see ``materials.py``.

Stability: dt <= sqrt(eps_min mu_min / sum over axes wider than one cell of
1/dx^2), with the smallest permittivity and the smallest permeability on the
grid taken separately: E and H are staggered, so the update at an interface
pairs the permittivity of one cell with the permeability of its neighbour.

Example:
    >>> from strata_fdtd.em import EMFDTDSolver, CurrentSheet, GaussianPulse, EMPML
    >>> solver = EMFDTDSolver(shape=(400, 1, 1), resolution=1e-3)
    >>> solver.add_boundary(EMPML())
    >>> solver.add_source(CurrentSheet("z", "x", 50e-3, GaussianPulse(10e9)))
    >>> probe = solver.add_probe("at 150 mm", (150e-3,))
    >>> solver.run(duration=1e-9)
    >>> probe.E.shape
    (…, 3)
"""

from __future__ import annotations

import copy
from typing import Literal

import numpy as np
from numpy.typing import NDArray

try:
    from strata_fdtd import _kernels
except ImportError:
    _kernels = None  # type: ignore[assignment]

from .boundaries import EMPML
from .materials import VACUUM, Dielectric, ade_system
from .sources import (
    CurrentSheet,
    ElectricDipole,
    GaussianPulse,
    PlaneWave,
    RampedSine,
    _is_background,
)

__all__ = [
    "EMFDTDSolver",
    "EMPML",
    "Probe",
    "ElectricDipole",
    "CurrentSheet",
    "PlaneWave",
    "GaussianPulse",
    "RampedSine",
    "Dielectric",
    "VACUUM",
]


class Probe:
    """Field samples in one cell: ``E`` and ``H`` of shape (steps, 3), times ``t``.

    The Yee scheme keeps E at integer steps and H at half steps, so ``E`` is
    sampled at ``t`` and ``H`` at ``t - dt / 2``; ``H_at_t`` averages adjacent
    H samples onto ``t[:-1]``.

    Example:
        >>> probe = solver.add_probe("after the slab", (20e-3,))
        >>> spectrum = np.fft.fft(probe.E[:, 2])
    """

    def __init__(self, name: str, cell: tuple[int, int, int]):
        self.name = name
        self.cell = cell
        self._E: list[NDArray[np.float64]] = []
        self._H: list[NDArray[np.float64]] = []
        self._t: list[float] = []

    @property
    def E(self) -> NDArray[np.float64]:
        """Electric field samples in V/m, shape (steps, 3) for x, y, z, at times ``t``."""
        return np.array(self._E).reshape(len(self._E), 3)

    @property
    def H(self) -> NDArray[np.float64]:
        """Magnetic field samples in A/m, shape (steps, 3), at times ``t - dt / 2``."""
        return np.array(self._H).reshape(len(self._H), 3)

    @property
    def H_at_t(self) -> NDArray[np.float64]:
        """Magnetic field averaged onto the integer steps, shape (steps - 1, 3), at ``t[:-1]``."""
        H = self.H
        return 0.5 * (H[:-1] + H[1:])

    @property
    def t(self) -> NDArray[np.float64]:
        """Sample times of ``E`` in seconds."""
        return np.array(self._t)

    def clear(self) -> None:
        """Forget the samples."""
        self._E.clear()
        self._H.clear()
        self._t.clear()

    def __len__(self) -> int:
        return len(self._t)


class _ADEGroup:
    """Cells of one dispersive medium, for one field component."""

    def __init__(self, material: Dielectric, component: int, index: NDArray[np.int64], dt: float):
        self.component = component
        self.index = index
        M, N, C = ade_system(material, dt)
        self.M, self.N, self.C = M, N, C
        self.eps_inf = material.eps_inf
        self.state = np.zeros((len(C), index.size))
        self.old = np.zeros(index.size)

    def begin(self, D: NDArray[np.float64]) -> None:
        self.old = D[self.component].reshape(-1)[self.index]

    def end(self, D: NDArray[np.float64], E: NDArray[np.float64]) -> None:
        new = D[self.component].reshape(-1)[self.index]
        self.state = self.M @ self.state + np.outer(self.N, (self.old + new) / 2)
        E[self.component].reshape(-1)[self.index] = (new - self.C @ self.state) / self.eps_inf


class EMFDTDSolver:
    """Finite-difference time-domain solver for Maxwell's equations.

    Args:
        shape: Grid dimensions (nx, ny, nz) in cells; 1 marks a 1D or 2D problem
        resolution: Cell spacing in metres, the same on every axis
        background: Medium the grid starts filled with (default vacuum)
        courant: Fraction of the stability limit for the timestep (default 0.95)
        backend: "native" for the compiled C++ kernels (ImportError if they are
            not installed), "python" for NumPy, or "auto" (default) for the
            kernels when installed and NumPy otherwise

    Attributes:
        E, H, D: Field arrays of shape (3, nx, ny, nz), components x, y, z
        eps, mu: Per-cell permittivity in F/m and permeability in H/m
        dt: Timestep in seconds
        time: Current simulation time in seconds
        step_count: Number of timesteps completed

    Example:
        >>> solver = EMFDTDSolver(shape=(200, 200, 1), resolution=1e-3)
        >>> solver.set_material(FR4, np.zeros(solver.shape, bool))  # doctest: +SKIP
    """

    def __init__(
        self,
        shape: tuple[int, int, int],
        resolution: float,
        *,
        background: Dielectric = VACUUM,
        courant: float = 0.95,
        backend: Literal["auto", "native", "python"] = "auto",
    ):
        if backend not in ("auto", "native", "python"):
            raise ValueError(f"backend must be 'auto', 'native' or 'python', got {backend!r}")
        if backend == "native" and _kernels is None:
            raise ImportError(
                "Native FDTD kernels not available. "
                "Install with: pip install -e '.[native]' "
                "(requires CMake and C++ compiler)"
            )
        if len(shape) != 3 or any(int(n) < 1 for n in shape):
            raise ValueError(f"shape must be three positive integers, got {shape}")
        if all(int(n) == 1 for n in shape):
            raise ValueError("shape needs at least one axis wider than one cell")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if not 0 < courant <= 1:
            raise ValueError("courant must be in (0, 1]")
        self.shape = tuple(int(n) for n in shape)
        self.dx = float(resolution)
        self.background = background
        self.courant = courant
        self._use_native = backend != "python" and _kernels is not None

        self.E = np.zeros((3, *self.shape))
        self.H = np.zeros((3, *self.shape))
        self.D = np.zeros((3, *self.shape))

        self._materials: dict[int, Dielectric] = {0: background}
        self._ids: dict[Dielectric, int] = {background: 0}
        self._material_id = np.zeros(self.shape, dtype=np.uint8)
        self.eps = np.full(self.shape, background.eps_inf)
        self.mu = np.full(self.shape, background.mu)

        self._e_interior = []
        self._hi, self._lo, self._last = [], [], []
        for c in range(3):
            inside_e: list[slice] = [slice(None)] * 3
            for b in range(3):
                if b != c and self.shape[b] > 1:
                    inside_e[b] = slice(1, None)
            self._e_interior.append(tuple(inside_e))
        for a in range(3):
            hi: list[slice] = [slice(None)] * 4
            lo: list[slice] = [slice(None)] * 4
            hi[a + 1], lo[a + 1] = slice(1, None), slice(None, -1)
            self._hi.append(tuple(hi))
            self._lo.append(tuple(lo))
            last: list[slice] = [slice(None)] * 4
            last[a + 1] = slice(-1, None)
            self._last.append(tuple(last))
        self._inv_dx = 1.0 / self.dx
        self._diffs = [np.zeros((3, *self.shape)) for _ in range(3)]
        self._curl_field = np.zeros((3, *self.shape))
        self._tmp = np.zeros((3, *self.shape))

        self._sources: list = []
        self._waves: list[PlaneWave] = []
        self._probes: dict[str, Probe] = {}
        self._boundaries: list[EMPML] = []
        self._ade: list[_ADEGroup] | None = None
        self._snapshots: list[tuple[float, NDArray[np.float64]]] = []
        self._snapshot_interval: int | None = None
        self._time = 0.0
        self._step_count = 0
        self._dt = self._stable_timestep()
        self._set_coefficients()

    def _stable_timestep(self, eps=None, mu=None) -> float:
        """Largest stable timestep for the media and the live axes.

        The minima are independent: a cell's permittivity couples to the
        neighbouring cell's permeability.
        """
        eps = self.eps if eps is None else eps
        mu = self.mu if mu is None else mu
        c_max = 1.0 / np.sqrt(eps.min() * mu.min())
        live = sum(1.0 / self.dx**2 for n in self.shape if n > 1)
        return self.courant / (c_max * np.sqrt(live))

    def _set_coefficients(self) -> None:
        self._inv_eps = 1.0 / self.eps
        self._dt_over_mu = self._dt / self.mu

    @property
    def dt(self) -> float:
        """Timestep in seconds."""
        return self._dt

    @property
    def using_native(self) -> bool:
        """True if the compiled C++ kernels do the field updates."""
        return self._use_native

    @property
    def time(self) -> float:
        """Current simulation time in seconds."""
        return self._time

    @property
    def step_count(self) -> int:
        """Number of timesteps completed."""
        return self._step_count

    @property
    def Ex(self) -> NDArray[np.float64]:
        """Electric field x component in V/m, shape (nx, ny, nz)."""
        return self.E[0]

    @property
    def Ey(self) -> NDArray[np.float64]:
        """Electric field y component in V/m."""
        return self.E[1]

    @property
    def Ez(self) -> NDArray[np.float64]:
        """Electric field z component in V/m."""
        return self.E[2]

    @property
    def Hx(self) -> NDArray[np.float64]:
        """Magnetic field x component in A/m."""
        return self.H[0]

    @property
    def Hy(self) -> NDArray[np.float64]:
        """Magnetic field y component in A/m."""
        return self.H[1]

    @property
    def Hz(self) -> NDArray[np.float64]:
        """Magnetic field z component in A/m."""
        return self.H[2]

    def cell(self, position: tuple[float, ...] | float) -> tuple[int, int, int]:
        """Grid cell containing a point given in metres (one to three values)."""
        values = (position,) if np.isscalar(position) else tuple(position)
        if not 1 <= len(values) <= 3:
            raise ValueError("position needs one to three values in metres")
        cells = [
            min(max(int(np.floor(v / self.dx + 1e-9)), 0), n - 1)
            for v, n in zip(values, self.shape, strict=False)
        ]
        return tuple(cells + [0] * (3 - len(cells)))

    def set_material(self, material: Dielectric, mask: NDArray[np.bool_]) -> None:
        """Fill the cells of a boolean ``mask`` with a ``Dielectric``.

        Set material regions before stepping (or after ``reset()``): the fields
        and pole states belong to the media they were computed in. Materials
        that need a smaller timestep must also come before any boundary. With a
        ``PlaneWave``, media other than the background go strictly inside its
        box. A refused call leaves the solver unchanged.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError(f"Mask shape {mask.shape} doesn't match solver shape {self.shape}")
        if self._step_count:
            raise RuntimeError("Set material regions before stepping, or call reset() first")
        material_id = self._ids.get(material, len(self._materials))
        if material_id > 255:
            raise ValueError("Maximum of 256 materials reached")
        eps, mu = self.eps.copy(), self.mu.copy()
        eps[mask] = material.eps_inf
        mu[mask] = material.mu
        limit = self._stable_timestep(eps, mu)
        if limit < self._dt and self._boundaries:
            raise RuntimeError(
                "This material needs a smaller timestep. Set material regions before "
                "adding boundaries."
            )
        if not _is_background(material, self.background):
            for wave in self._waves:
                wave.check_cells(mask)

        self._materials[material_id] = material
        self._ids[material] = material_id
        self._material_id[mask] = material_id
        self.eps, self.mu = eps, mu
        self._ade = None
        self._dt = min(self._dt, limit)
        self._set_coefficients()

    def add_source(self, source: ElectricDipole | CurrentSheet | PlaneWave) -> None:
        """Add an electric current density source or a plane wave.

        The solver keeps its own bound copy, so one source may drive several
        solvers. Current impressed on the conducting outer faces is shorted out.
        """
        bound = copy.copy(source)
        bound.bind(self)
        (self._waves if isinstance(bound, PlaneWave) else self._sources).append(bound)

    def add_probe(self, name: str, position: tuple[float, ...]) -> Probe:
        """Record E and H in the cell at ``position`` (metres); returns the ``Probe``."""
        probe = Probe(name, self.cell(position))
        self._probes[name] = probe
        return probe

    def add_boundary(self, boundary: EMPML) -> None:
        """Add an absorbing layer. Add it after any medium that lowers the timestep,
        which the layer is fitted to. The solver keeps its own copy of the layer,
        with its own memory variables."""
        layer = copy.copy(boundary)
        layer.initialize(self)
        for wave in self._waves:
            wave.check_layer(self, layer)
        self._boundaries.append(layer)

    def enable_snapshots(self, interval: int) -> None:
        """Keep a copy of E every ``interval`` steps in ``get_snapshots()``."""
        self._snapshot_interval = interval

    def _ade_groups(self) -> list[_ADEGroup]:
        if self._ade is None:
            self._ade = []
            for material_id, material in self._materials.items():
                if not material.is_dispersive:
                    continue
                index = np.flatnonzero(self._material_id == material_id)
                if not index.size:
                    continue
                for c in range(3):
                    self._ade.append(_ADEGroup(material, c, index, self._dt))
        return self._ade

    def _difference(self, F, out, axis: int, forward: bool) -> None:
        """Write into ``out`` (F[i+1] - F[i]) / dx at index i, or (F[i] - F[i-1]) / dx
        at index i, zero elsewhere.

        The forward difference on the last slice sees the perfect conductor
        beyond the grid, where the field is zero; the backward difference on the
        first slice is never used, as that tangential field sits on the conductor.
        """
        hi, lo = self._hi[axis], self._lo[axis]
        out.fill(0.0)
        np.subtract(F[hi], F[lo], out=out[lo if forward else hi])
        out[lo if forward else hi] *= self._inv_dx
        if forward and self.shape[axis] > 1:
            np.multiply(F[self._last[axis]], -self._inv_dx, out=out[self._last[axis]])

    def _curl(self, diffs: list, out) -> None:
        for c in range(3):
            np.subtract(
                diffs[(c + 1) % 3][(c - 1) % 3], diffs[(c - 1) % 3][(c + 1) % 3], out=out[c]
            )

    def _update_h(self) -> None:
        """H -= (dt / mu) curl E, with the difference arrays stretched by any boundary."""
        # Boundaries and plane waves both edit the differences before the curl.
        if self._use_native and not (self._boundaries or self._waves):
            _kernels.em_update_h(self.E, self.H, self._dt_over_mu, self._inv_dx)
            return
        for a in range(3):
            if self._use_native:
                _kernels.em_differences(self.E, self._diffs[a], a, True, self._inv_dx)
            else:
                self._difference(self.E, self._diffs[a], a, forward=True)
        for boundary in self._boundaries:
            boundary.h_step(self._diffs)
        for wave in self._waves:
            wave.h_step(self, self._diffs)
        if self._use_native:
            _kernels.em_curl_h(*self._diffs, self.H, self._dt_over_mu)
            return
        self._curl(self._diffs, self._curl_field)
        for c in range(3):
            np.multiply(self._curl_field[c], self._dt_over_mu, out=self._tmp[c])
            self.H[c] -= self._tmp[c]

    def _update_d(self) -> None:
        """D += dt curl H, likewise."""
        dt = self._dt
        if self._use_native and not (self._boundaries or self._waves):
            _kernels.em_update_d(self.H, self.D, dt, self._inv_dx)
            return
        for a in range(3):
            if self._use_native:
                _kernels.em_differences(self.H, self._diffs[a], a, False, self._inv_dx)
            else:
                self._difference(self.H, self._diffs[a], a, forward=False)
        for boundary in self._boundaries:
            boundary.e_step(self._diffs)
        for wave in self._waves:
            wave.e_step(self._diffs)
        if self._use_native:
            _kernels.em_curl_d(*self._diffs, self.D, dt)
            return
        self._curl(self._diffs, self._curl_field)
        for c in range(3):
            np.multiply(self._curl_field[c], dt, out=self._tmp[c])
            self.D[c][self._e_interior[c]] += self._tmp[c][self._e_interior[c]]

    def step(self) -> None:
        """Advance the fields by one timestep."""
        dt = self._dt
        groups = self._ade_groups()
        for g in groups:
            g.begin(self.D)

        self._update_h()
        self._update_d()

        for source in self._sources:
            value = float(source.waveform(self._time + dt / 2)) * dt
            source.inject(self, value)

        if self._use_native:
            _kernels.em_update_e(self.D, self.E, self._inv_eps)
        else:
            np.multiply(self.D, self._inv_eps[None], out=self.E)
        for g in groups:
            g.end(self.D, self.E)

        self._time += dt
        self._step_count += 1

        for probe in self._probes.values():
            cell = (slice(None), *probe.cell)
            probe._t.append(self._time)
            probe._E.append(self.E[cell].copy())
            probe._H.append(self.H[cell].copy())
        if self._snapshot_interval and self._step_count % self._snapshot_interval == 0:
            self._snapshots.append((self._time, self.E.copy()))

    def run(
        self,
        duration: float | None = None,
        progress: bool = False,
        *,
        steps: int | None = None,
    ) -> None:
        """Run for a time in seconds or for a number of steps.

        Args:
            duration: Simulation time in seconds (optional when ``steps`` is given)
            progress: If True, show a progress bar
            steps: Exact number of timesteps (alternative to ``duration``)
        """
        if (duration is None) == (steps is None):
            raise ValueError("Specify either duration or steps")
        n_steps = int(np.ceil(duration / self._dt)) if duration is not None else int(steps)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(range(n_steps), desc="EM FDTD")
        else:
            iterator = range(n_steps)
        for _ in iterator:
            self.step()

    def compute_energy(self) -> float:
        """Field energy in joules, excluding the energy held in medium poles."""
        return 0.5 * self.dx**3 * ((self.E**2 * self.eps).sum() + (self.H**2 * self.mu).sum())

    def get_snapshots(self) -> list[tuple[float, NDArray[np.float64]]]:
        """Snapshots of E as ``(time, array of shape (3, nx, ny, nz))``."""
        return list(self._snapshots)

    def reset(self) -> None:
        """Zero the fields, sources' effects and recorded data, keeping the setup."""
        self.E.fill(0)
        self.H.fill(0)
        self.D.fill(0)
        for g in self._ade_groups():
            g.state.fill(0)
            g.old.fill(0)
        for boundary in self._boundaries:
            boundary.reset()
        for wave in self._waves:
            wave.reset()
        for probe in self._probes.values():
            probe.clear()
        self._snapshots.clear()
        self._time = 0.0
        self._step_count = 0
