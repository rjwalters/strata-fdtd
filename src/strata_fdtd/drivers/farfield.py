"""Pressure anywhere outside a closed surface (Kirchhoff-Helmholtz integral).

Lets a small grid around a speaker give its response at 1 m, 3 m or any angle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from strata_fdtd.boundaries import PML

if TYPE_CHECKING:
    from strata_fdtd.core.solver import FDTDSolver


class FarFieldSurface:
    """Records pressure and normal velocity on a box, at chosen frequencies.

    Create it with ``FDTDSolver.add_far_field_surface``. Everything that makes or
    scatters sound must be inside the box; the box must be in air and outside
    any absorbing boundary. Results describe free space all round.

    Args:
        solver: Solver to record from
        margin: Cells between the grid's edge and the box
        frequencies: Frequencies to keep (Hz)
        every: Record every n-th step. None picks a safe value for ``max(frequencies)``,
            assuming the drive has little content above twice that.
    """

    def __init__(
        self,
        solver: FDTDSolver,
        margin: int,
        frequencies: NDArray[np.floating],
        every: int | None = None,
    ):
        if not solver.grid.is_uniform:
            raise ValueError("The far-field surface needs a uniform grid")
        self.frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
        if self.frequencies.min() <= 0:
            raise ValueError("Frequencies must be positive")
        if margin < 1 or min(solver.shape) - 2 * margin < 3:
            raise ValueError(f"A margin of {margin} cells does not fit grid {solver.shape}")
        for boundary in solver._boundaries:
            if isinstance(boundary, PML) and margin <= boundary.depth:
                raise ValueError(
                    f"The box must lie outside the PML: use a margin above {boundary.depth} cells"
                )
        if every is None:
            every = max(1, int(1 / (solver.dt * 8 * self.frequencies.max())))
        self.every = every
        self.c, self.rho = solver.c, solver.rho
        self._dt = solver.dt
        self._w = 2 * np.pi * self.frequencies

        coords = (solver.grid.x_coords, solver.grid.y_coords, solver.grid.z_coords)
        first, last = [margin] * 3, [n - 1 - margin for n in solver.shape]
        self.lower = np.array([coords[k][first[k]] for k in range(3)])
        self.upper = np.array([coords[k][last[k]] for k in range(3)])
        points, normals, areas = [], [], []
        self._p_idx, self._v_idx = [], []
        for a in range(3):
            u, w = (k for k in range(3) if k != a)
            uu, ww = np.meshgrid(np.arange(first[u], last[u] + 1), np.arange(first[w], last[w] + 1), indexing="ij")
            uu, ww = uu.ravel(), ww.ravel()
            # The surface runs through cell centres, so edge cells count half.
            area = np.full(len(uu), solver.dx**2)
            for g, ax in ((uu, u), (ww, w)):
                area[(g == first[ax]) | (g == last[ax])] *= 0.5
            for at, sign in ((first[a], -1.0), (last[a], 1.0)):
                idx = [None, None, None]
                idx[a], idx[u], idx[w] = np.full(len(uu), at), uu, ww
                if not solver.geometry[tuple(idx)].all():
                    raise ValueError("The far-field surface cuts through solid cells")
                if solver._material_id[tuple(idx)].any():
                    raise ValueError("The far-field surface cuts through a material")
                here = np.ravel_multi_index(tuple(idx), solver.shape)
                idx[a] = idx[a] - 1
                self._p_idx.append(here)
                self._v_idx.append((a, np.ravel_multi_index(tuple(idx), solver.shape)))
                points.append(np.stack([coords[k][here_k] for k, here_k in
                                        enumerate(np.unravel_index(here, solver.shape))], axis=1))
                normal = np.zeros((len(uu), 3))
                normal[:, a] = sign
                normals.append(normal)
                areas.append(area)
        self.points, self.normals = np.concatenate(points), np.concatenate(normals)
        self.areas = np.concatenate(areas)
        self._sign = [-1.0, 1.0] * 3
        self.reset()

    def reset(self) -> None:
        """Clear the recording."""
        shape = (len(self.frequencies), len(self.areas))
        self._p = np.zeros(shape, dtype=np.complex64)
        self._v = np.zeros(shape, dtype=np.complex64)

    def record(self, solver: FDTDSolver, step: int, time: float) -> None:
        """Add one step. ``time`` is the time of the pressure now in the solver."""
        if step % self.every:
            return
        p = solver.p.ravel()
        fields = (solver.vx.ravel(), solver.vy.ravel(), solver.vz.ravel())
        ps = np.concatenate([p[k] for k in self._p_idx])
        vs = np.concatenate([
            s * 0.5 * (fields[a][below] + fields[a][here])
            for s, here, (a, below) in zip(self._sign, self._p_idx, self._v_idx, strict=True)
        ])
        step_dt = self._dt * self.every
        # Velocity is half a step older than pressure.
        phase_p = (np.exp(-1j * self._w * time) * step_dt).astype(np.complex64)
        phase_v = (np.exp(-1j * self._w * (time - self._dt / 2)) * step_dt).astype(np.complex64)
        self._p += phase_p[:, None] * ps
        self._v += phase_v[:, None] * vs

    def pressure(self, points: NDArray[np.floating]) -> NDArray[np.complexfloating]:
        """Pressure spectrum at points (m, grid coordinates).

        Returns:
            Complex array (n_frequencies, n_points) in Pa s. Divide by the drive's
            spectrum, e.g. ``driver.spectrum("voltage", f)``, for Pa per volt.
        """
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if np.any(np.all((points >= self.lower) & (points <= self.upper), axis=1)):
            raise ValueError("Points must be outside the recording surface")
        out = np.empty((len(self.frequencies), len(points)), dtype=complex)
        for m, x in enumerate(points):
            d = x - self.points
            r = np.linalg.norm(d, axis=1)
            cos = np.einsum("ij,ij->i", d, self.normals) / r
            for n, w in enumerate(self._w):
                k = w / self.c
                g = np.exp(-1j * k * r) / (4 * np.pi * r) * self.areas
                out[n, m] = np.sum(g * (self._p[n] * (1j * k + 1 / r) * cos + 1j * w * self.rho * self._v[n]))
        return out
