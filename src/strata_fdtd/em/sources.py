"""Sources for the Yee-grid solver: impressed currents and a plane wave.

``ElectricDipole`` and ``CurrentSheet`` add ``-J`` to the displacement update,
so they radiate whatever else is in the grid and never reflect what arrives at
them; their waveform is a current density in A/m^2. ``PlaneWave`` is a
total-field/scattered-field source whose waveform is the incident electric
field in V/m. A waveform is any callable of time; ``GaussianPulse`` and
``RampedSine`` are provided.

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

from .boundaries import EMPML

if TYPE_CHECKING:
    from .materials import Dielectric
    from .solver import EMFDTDSolver

_COMPONENTS = {"x": 0, "y": 1, "z": 2}
_DIRECTIONS = {s + name: (a, int(s + "1")) for name, a in _COMPONENTS.items() for s in "+-"}

# Absorbing layer that ends the incident grid. It costs a few hundred cells of a
# 1D grid, so it is much deeper than a layer on the main grid would be.
_INCIDENT_PML = {"depth": 40, "axis": "x", "reflection": 1e-10}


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
        amplitude: Peak current density in A/m^2 (electric field in V/m
            for a ``PlaneWave``)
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


def _is_background(material: Dielectric, background: Dielectric) -> bool:
    """Whether two media respond alike, whatever they are called."""
    return all(
        getattr(material, name) == getattr(background, name)
        for name in ("eps_r", "mu_r", "sigma", "poles")
    )


@dataclass
class PlaneWave:
    """Plane wave that exists only inside a box: total field inside, scattered outside.

    A total-field/scattered-field source. The fields the solver holds (and that
    probes and snapshots record) are the total field inside the box and on its
    faces, and the scattered field, total minus incident, outside it. In an
    empty grid nothing leaves the box beyond rounding error. Which of the two a
    sample holds depends on the component's own Yee position, so a probe on a
    high face mixes both (see ``docs/em-solver.md``).

    The incident wave is computed on a private 1D grid with the same cell size,
    timestep and background medium, so it has the dispersion of the main grid.
    It travels along a grid axis; oblique incidence is not supported.

    Args:
        component: Axis of the incident electric field ('x', 'y' or 'z'),
            transverse to ``direction``
        direction: Sense of travel: '+x', '-x', '+y', '-y', '+z' or '-z', along
            an axis wider than one cell
        box: ``(low, high)`` in metres for each axis wider than one cell, in x,
            y, z order: one pair (an interval) in 1D, two in 2D, three in 3D.
            Faces snap to the nearest multiple of the resolution and must stay
            clear of the grid's outer faces and of any absorbing layer
        waveform: Incident electric field in V/m against time, on the plane one
            cell upstream of the face where the wave enters the box

    Scatterers must lie strictly inside the box: every cell on or outside its
    faces has to be the background medium, the only one the incident grid
    represents.

    Example:
        >>> box = ((20e-3, 60e-3), (20e-3, 60e-3))
        >>> solver.add_source(PlaneWave("z", "+x", box, GaussianPulse(10e9)))
    """

    component: str
    direction: str
    box: tuple[tuple[float, float], ...]
    waveform: Callable

    def bind(self, solver: EMFDTDSolver) -> None:
        """Validate the wave against a solver and find the corrections it needs."""
        if self.direction not in _DIRECTIONS:
            raise ValueError(
                f"direction must be one of {', '.join(_DIRECTIONS)} (along a grid axis), "
                f"got {self.direction!r}"
            )
        if self.component not in _COMPONENTS:
            raise ValueError(f"component must be 'x', 'y' or 'z', got {self.component!r}")
        self._axis, self._sense = _DIRECTIONS[self.direction]
        self._component = _COMPONENTS[self.component]
        if self._component == self._axis:
            raise ValueError("A plane wave is transverse: component must differ from direction")
        self._live = [b for b in range(3) if solver.shape[b] > 1]
        if self._axis not in self._live:
            raise ValueError(f"Cannot travel along {self.direction}: that axis is one cell wide")
        self._faces = self._snap_box(solver)
        for layer in solver._boundaries:
            self.check_layer(solver, layer)
        others = [
            key
            for key, material in solver._materials.items()
            if not _is_background(material, solver.background)
        ]
        self.check_cells(np.isin(solver._material_id, others))

        # H is the third axis; its sign makes E x H point along the travel.
        self._h_component = 3 - self._axis - self._component
        cyclic = (self._component - self._axis) % 3 == 1
        self._h_sign = -self._sense * (1 if cyclic else -1)
        self._h_terms = self._terms(solver, electric=False)
        self._e_terms = self._terms(solver, electric=True)
        self._incident: EMFDTDSolver | None = None

    def _snap_box(self, solver: EMFDTDSolver) -> dict[int, tuple[int, int]]:
        """Grid planes of the faces, per live axis."""
        pairs = np.asarray(self.box, dtype=float)
        if pairs.shape != (len(self._live), 2) or not np.isfinite(pairs).all():
            raise ValueError(
                f"box needs one (low, high) pair for each of the {len(self._live)} axes "
                f"wider than one cell, got {self.box}"
            )
        faces = {}
        for b, pair in zip(self._live, pairs, strict=True):
            low, high = (int(v) for v in np.rint(pair / solver.dx))
            if not 1 <= low < high <= solver.shape[b] - 1:
                raise ValueError(
                    f"box spans cells {low} to {high} on {'xyz'[b]}; it needs "
                    f"1 <= low < high <= {solver.shape[b] - 1}"
                )
            faces[b] = (low, high)
        return faces

    def check_layer(self, solver: EMFDTDSolver, layer: EMPML) -> None:
        """Refuse an absorbing layer that the box touches."""
        for axis, depth in layer.depths():
            low, high = self._faces[axis]
            if low <= depth or high >= solver.shape[axis] - depth:
                raise ValueError(
                    f"The plane-wave box spans cells {low} to {high} on {'xyz'[axis]} and "
                    f"touches the absorbing layer, {depth} cells deep on each side of "
                    f"{solver.shape[axis]}"
                )

    def check_cells(self, cells: NDArray[np.bool_]) -> None:
        """Refuse ``cells`` of another medium unless strictly inside the box."""
        inside = [slice(None)] * 3
        for b, (low, high) in self._faces.items():
            inside[b] = slice(low + 1, high)
        outside = cells.copy()
        outside[tuple(inside)] = False
        if outside.any():
            raise ValueError(
                f"{int(outside.sum())} cells of a medium other than the background are on or "
                "outside the faces of the plane-wave box, where the incident field cannot "
                "be represented; keep scatterers strictly inside"
            )

    def _total(self, solver: EMFDTDSolver, component: int, electric: bool) -> NDArray[np.bool_]:
        """Where a field component holds the total field."""
        total = np.ones(solver.shape, bool)
        for b, (low, high) in self._faces.items():
            # E is half a cell along its own axis, H along the other two.
            offset = 0.5 if (b == component) == electric else 0.0
            at = np.arange(solver.shape[b]) + offset
            total &= ((at >= low) & (at <= high)).reshape([-1 if d == b else 1 for d in range(3)])
        return total

    def _terms(self, solver: EMFDTDSolver, electric: bool) -> list:
        """Corrections to the differences that update E (``electric``) or H.

        Each difference pairs a location with two samples of the other field.
        Where one sample is on the other side of the box surface, the incident
        field there is added (total location) or taken away (scattered one).
        Returns ``(axis, component, cells, weights, incident_indices)``.
        """
        source = self._h_component if electric else self._component
        low, high = self._faces[self._axis]
        entry = low if self._sense > 0 else high
        start = _INCIDENT_PML["depth"] + 1  # incident node on the entry face
        source_total = self._total(solver, source, not electric)
        terms = []
        for a in self._live:
            if a == source:
                continue
            here_total = self._total(solver, 3 - a - source, electric)
            # H takes forward differences (samples i + 1, i), E backward (i, i - 1).
            for shift, sign in ((0, 1), (-1, -1)) if electric else ((1, 1), (0, -1)):
                there = np.roll(source_total, -shift, axis=a)
                weight = here_total.astype(np.int8) - there.astype(np.int8)
                if shift:  # no sample beyond the grid
                    edge = [slice(None)] * 3
                    edge[a] = -1 if shift > 0 else 0
                    weight[tuple(edge)] = 0
                cells = np.nonzero(weight)
                at = cells[self._axis] + (shift if a == self._axis else 0)
                steps = self._sense * (at - entry)
                if electric and self._sense < 0:
                    steps -= 1  # H sits half a cell beyond its index
                terms.append(
                    (
                        a,
                        source,
                        np.ravel_multi_index(cells, solver.shape),
                        sign * weight[cells] / solver.dx,
                        start + steps,
                    )
                )
        return terms

    def _incident_grid(self, solver: EMFDTDSolver) -> EMFDTDSolver:
        """A 1D grid running along +x: E in z, H in y, driven one cell before the face."""
        low, high = self._faces[self._axis]
        depth = _INCIDENT_PML["depth"]
        grid = type(solver)(
            (2 * depth + high - low + 4, 1, 1),
            solver.dx,
            background=solver.background,
            backend="native" if solver.using_native else "python",
        )
        grid._dt = solver.dt  # no larger than the 1D limit
        grid._set_coefficients()
        grid._time = solver.time
        grid.add_boundary(EMPML(**_INCIDENT_PML))
        grid.E[2, depth] = float(self.waveform(solver.time))
        return grid

    def h_step(self, solver: EMFDTDSolver, diffs: list) -> None:
        """Correct the differences of E with E^n, then advance the incident grid."""
        if self._incident is None:
            # Built at the first step, when the timestep can no longer change.
            self._incident = self._incident_grid(solver)
        grid = self._incident
        self._apply(diffs, self._h_terms, grid.E[2].reshape(-1))
        grid.step()
        grid.E[2, _INCIDENT_PML["depth"]] = float(self.waveform(grid.time))

    def e_step(self, diffs: list) -> None:
        """Correct the differences of H with H^{n+1/2}."""
        self._apply(diffs, self._e_terms, self._h_sign * self._incident.H[1].reshape(-1))

    @staticmethod
    def _apply(diffs: list, terms: list, incident: NDArray[np.float64]) -> None:
        for axis, component, cells, weights, at in terms:
            diffs[axis][component].reshape(-1)[cells] += weights * incident[at]

    def reset(self) -> None:
        """Discard the incident field."""
        self._incident = None
