"""Convolutional perfectly matched layer (CPML) for the electromagnetic solver.

Inside the layer each transverse derivative is stretched by
``1 / s`` with ``s = kappa + sigma / (alpha + i w)``, so a wave dies away at
any angle without reflection from the inner edge. The convolution with the
``sigma / (alpha + i w)`` part is recursive, with one memory variable per
field component, per layer and per side.

Example:
    >>> from strata_fdtd.em import EMFDTDSolver, EMPML
    >>> solver = EMFDTDSolver(shape=(200, 1, 1), resolution=1e-3)
    >>> solver.add_boundary(EMPML(depth=10))
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .solver import EMFDTDSolver


class EMPML:
    """Anechoic grid edges for the electromagnetic solver.

    Args:
        depth: Number of cells in the layer (default 10)
        axis: Which axes to absorb ('all', 'x', 'y', 'z' or a tuple); an
            axis one cell wide carries no wave and is skipped
        order: Polynomial order of the sigma profile (default 3)
        max_sigma: Conductivity scale at the outer edge in 1/s. None chooses
            it for a theoretical reflection of ``reflection`` at normal incidence
        alpha_max: Frequency shift at the inner edge in 1/s (default 0); a
            value near the lowest frequency of interest helps with evanescent fields
        kappa_max: Stretch factor at the outer edge (default 1)
        reflection: Theoretical reflection the default profile is chosen for

    Example:
        >>> solver.add_boundary(EMPML(depth=10, axis='all'))
    """

    def __init__(
        self,
        depth: int = 10,
        axis: Literal["all", "x", "y", "z"] | tuple[str, ...] = "all",
        *,
        order: int = 3,
        max_sigma: float | None = None,
        alpha_max: float = 0.0,
        kappa_max: float = 1.0,
        reflection: float = 1e-6,
    ):
        if depth < 1:
            raise ValueError(f"PML depth must be at least 1, got {depth}")
        self.depth = depth
        self.axes = (
            ("x", "y", "z") if axis == "all" else ((axis,) if isinstance(axis, str) else axis)
        )
        self.order = order
        self.max_sigma = max_sigma
        self.alpha_max = alpha_max
        self.kappa_max = kappa_max
        self.reflection = reflection
        self._layers: list[dict] = []

    def initialize(self, solver: EMFDTDSolver) -> None:
        """Work out the coefficients and memory variables for a solver."""
        self._layers = []
        dx, dt = solver.dx, solver.dt
        for name in self.axes:
            a = "xyz".index(name)
            n = solver.shape[a]
            d = min(self.depth, (n - 1) // 2)
            if d < 1:
                continue
            length = d * dx
            peak = self.max_sigma
            if peak is None:
                peak = (
                    -(self.order + 1)
                    * solver.background.speed
                    * np.log(self.reflection)
                    / (2 * length)
                )
            positions = {
                "e": (np.arange(1, d + 1) * dx, np.arange(n - d, n) * dx),
                "h": ((np.arange(d) + 0.5) * dx, (np.arange(n - d, n) + 0.5) * dx),
            }
            inner = n * dx - length
            shape = list(solver.shape)
            shape[a] = d
            layer = {"axis": a}
            for kind, (low_at, high_at) in positions.items():
                depth_in = np.clip(
                    np.concatenate([(length - low_at) / length, (high_at - inner) / length]),
                    0.0,
                    1.0,
                )
                sigma = peak * depth_in**self.order
                kappa = 1.0 + (self.kappa_max - 1.0) * depth_in**self.order
                alpha = self.alpha_max * (1.0 - depth_in)
                zeta = sigma / kappa
                beta = alpha + zeta
                b = np.exp(-beta * dt)
                safe = np.where(beta > 0, beta, 1.0)
                c = np.where(beta > 0, zeta * (1.0 - b) / safe, zeta * dt)
                coeff = (b[:d], c[:d], 1.0 / kappa[:d]), (b[d:], c[d:], 1.0 / kappa[d:])
                slabs = (
                    (slice(1, d + 1), slice(n - d, n))
                    if kind == "e"
                    else (slice(0, d), slice(n - d, n))
                )
                layer[kind] = {
                    "coeff": coeff,
                    "slab": [
                        tuple(s if b_ == a else slice(None) for b_ in range(3)) for s in slabs
                    ],
                    "psi": [np.zeros((3, *shape)), np.zeros((3, *shape))],
                    "shape": tuple(d if b_ == a else 1 for b_ in range(3)),
                }
            self._layers.append(layer)

    def depths(self) -> list[tuple[int, int]]:
        """``(axis, cells)`` of the layer on each side, once initialized."""
        return [(layer["axis"], layer["e"]["shape"][layer["axis"]]) for layer in self._layers]

    def _stretch(self, diffs: list, kind: str) -> None:
        for layer in self._layers:
            a = layer["axis"]
            for side in (0, 1):
                b, c, inv_kappa = layer[kind]["coeff"][side]
                shape = layer[kind]["shape"]
                b, c, inv_kappa = b.reshape(shape), c.reshape(shape), inv_kappa.reshape(shape)
                for component in range(3):
                    if component == a:
                        continue
                    piece = diffs[a][component][layer[kind]["slab"][side]]
                    psi = layer[kind]["psi"][side][component]
                    psi *= b
                    psi += c * piece
                    piece -= psi
                    piece *= inv_kappa

    def h_step(self, diffs: list) -> None:
        """Stretch the differences of E that the magnetic update uses."""
        self._stretch(diffs, "h")

    def e_step(self, diffs: list) -> None:
        """Stretch the differences of H that the electric update uses."""
        self._stretch(diffs, "e")

    def reset(self) -> None:
        """Clear the memory variables."""
        for layer in self._layers:
            for kind in ("e", "h"):
                for psi in layer[kind]["psi"]:
                    psi.fill(0)
