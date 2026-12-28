"""Pressure anywhere outside a closed surface (Kirchhoff-Helmholtz integral).

Lets a small grid around a speaker give its response at 1 m, 3 m or any angle.

Conventions:
    - Sample ``n`` of a recording is the solver's state after the ``n``-th step: the
      pressure at ``t_n = (n + 1) * dt``, with the sources and drivers evaluated at
      ``n * dt`` during that step. Spectra here are sums multiplied by ``dt``, as
      ``CoupledDriver.spectrum``, so ``pressure / driver.spectrum`` has the right phase.
      ``np.fft.rfft`` of a probe recording and ``compute_waveform_spectrum`` number the
      samples from ``0 * dt`` instead, one step earlier.
    - The DFT is ``X(omega) = sum_n x[n] * exp(-i * omega * t_n)`` (``+i * omega * t``
      harmonic time dependence, outgoing 3D free-space Green's function
      ``G(r) = exp(-i * k * r) / (4 * pi * r)``).
    - In ``FDTDSolver.step()``, velocities ``(vx, vy, vz)`` live at half-step
      ``t_{n - 1/2}`` when ``p`` is recorded after ``step()`` at ``t_n``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from strata_fdtd.boundaries import PML

if TYPE_CHECKING:
    from strata_fdtd.core.solver import FDTDSolver


def compute_waveform_spectrum(
    waveform: Any,
    n_samples: int,
    dt: float,
    freqs: NDArray[np.floating] | None = None,
    *,
    n_fft: int | None = None,
) -> NDArray[np.complex128]:
    """Compute the DFT spectrum of an excitation waveform matching FDTD step timing.

    ``FDTDSolver._inject_sources()`` evaluates source waveforms at
    ``t_n = n * dt`` for ``n = 0, 1, ..., n_samples - 1``. Evaluating the
    waveform at those exact sample instants using the unweighted DFT convention
    matches ``np.fft.rfft`` of a recording numbered from ``0 * dt``. Multiply by
    ``dt`` (see :meth:`FarFieldSurface.drive_spectrum`) for the convention of
    ``CoupledDriver.spectrum``.

    Args:
        waveform: Object exposing ``.waveform(t, dt)``, a callable ``f(t)``,
            or a 1D array of time-domain samples.
        n_samples: Number of recorded FDTD timesteps.
        dt: Simulation timestep in seconds.
        freqs: Optional target frequencies in Hz. When ``None``, returns the
            ``rfft`` bins corresponding to ``n_fft`` (default ``n_samples``).
        n_fft: Optional FFT length when ``freqs`` is ``None``.

    Returns:
        Complex spectrum array of shape ``(n_freqs,)``.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    t = np.arange(n_samples, dtype=np.float64) * dt
    if hasattr(waveform, "waveform") and callable(waveform.waveform):
        samples = np.asarray(waveform.waveform(t, dt), dtype=np.float64)
    elif callable(waveform):
        samples = np.asarray(waveform(t), dtype=np.float64)
    else:
        samples = np.asarray(waveform, dtype=np.float64).ravel()
        if len(samples) < n_samples:
            padded = np.zeros(n_samples, dtype=np.float64)
            padded[: len(samples)] = samples
            samples = padded
        else:
            samples = samples[:n_samples]

    if freqs is None:
        fft_len = n_samples if n_fft is None else int(n_fft)
        return np.asarray(np.fft.rfft(samples, n=fft_len), dtype=np.complex128)

    freqs_arr = np.asarray(freqs, dtype=np.float64).ravel()
    kernel = np.exp(-1j * 2.0 * np.pi * freqs_arr[:, np.newaxis] * t[np.newaxis, :])
    return np.asarray(kernel @ samples, dtype=np.complex128)


class FarFieldSurface:
    """Records pressure and normal velocity on a box, at chosen frequencies.

    Create it with ``FDTDSolver.add_far_field_surface``. Everything that makes or
    scatters sound must be inside the box; the box must be in air and outside
    any absorbing boundary. Results describe free space all round.

    Args:
        solver: Solver to record from
        margin: Cells between the grid's edge and the box
        frequencies: Frequencies to keep (Hz)
        every: Record every n-th step. None picks a safe value for ``max(frequencies)``:
            the recording then samples at 8 times that frequency or faster, so only drive
            content above 7 times it could fold into the result.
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
        if every < 1:
            raise ValueError(f"every must be at least 1, got {every}")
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
        self.steps = 0
        shape = (len(self.frequencies), len(self.areas))
        self._p = np.zeros(shape, dtype=np.complex64)
        self._v = np.zeros(shape, dtype=np.complex64)

    def record(self, solver: FDTDSolver) -> None:
        """Add the solver's current state. The solver calls this after every step."""
        step = solver.step_count
        self.steps += 1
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
        time = solver.time + self._dt  # the pressure now is one step past the sources
        # Velocity is half a step older than pressure.
        phase_p = (np.exp(-1j * self._w * time) * step_dt).astype(np.complex64)
        phase_v = (np.exp(-1j * self._w * (time - self._dt / 2)) * step_dt).astype(np.complex64)
        self._p += phase_p[:, None] * ps
        self._v += phase_v[:, None] * vs

    def drive_spectrum(self, waveform: Any) -> NDArray[np.complexfloating]:
        """Spectrum of an excitation ``waveform`` over the steps recorded so far, per frequency.

        The waveform is sampled when the solver injects it, as a coupled driver's voltage is
        in ``driver.spectrum``, so ``pressure(points) / drive_spectrum(waveform)`` is the
        pressure per unit of drive. ``waveform`` is anything :func:`compute_waveform_spectrum`
        takes.
        """
        spectrum = compute_waveform_spectrum(waveform, self.steps, self._dt, self.frequencies)
        return np.asarray(spectrum * self._dt, dtype=np.complex128)

    def pressure(self, points: NDArray[np.floating]) -> NDArray[np.complexfloating]:
        """Pressure spectrum at points (m, grid coordinates).

        Returns:
            Complex array (n_frequencies, n_points) in Pa s. Divide by the drive's
            spectrum, e.g. ``driver.spectrum("voltage", f)`` or :meth:`drive_spectrum`,
            for Pa per unit of drive.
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


__all__ = ["FarFieldSurface", "compute_waveform_spectrum"]
