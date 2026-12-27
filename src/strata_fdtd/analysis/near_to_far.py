"""Kirchhoff-Helmholtz near-to-far-field acoustic transformation on staggered Yee grids.

Projects pressure and normal particle velocity recorded on a closed rectangular
Huygens surface surrounding an acoustic source (such as a loudspeaker enclosure)
inside a compact 3D FDTD domain to arbitrary far-field observation points without
requiring a multi-meter computational grid or modifying :class:`FDTDSolver`.

Conventions:
    - Discrete Fourier transform uses ``np.fft.rfft`` convention:
      ``X(omega) = sum_n x[n] * exp(-i * omega * n * dt)`` (``+i * omega * t``
      harmonic time dependence, outgoing 3D free-space Green's function
      ``G(r) = exp(-i * k * r) / (4 * pi * r)``).
    - In ``FDTDSolver.step()``, velocities ``(vx, vy, vz)`` live at half-step
      ``t_{n - 1/2}`` when ``p`` is recorded after ``step()`` at ``t_n``.
      Multiplying ``V_n(omega)`` by ``exp(+i * omega * dt / 2)`` phase-aligns
      pressure and normal velocity on the Huygens surface.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from strata_fdtd.core.grid import NonuniformGrid, UniformGrid
    from strata_fdtd.core.solver import FDTDSolver


BoxBounds = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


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
    matches :meth:`NearFieldBox.surface_spectra` and ``np.fft.rfft``.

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


class NearFieldBox:
    """Closed rectangular Huygens surface for 3D Kirchhoff-Helmholtz projection.

    Records staggered pressure and normal velocity across the 6 faces of the
    grid-aligned box enclosing cells ``[i0..i1] x [j0..j1] x [k0..k1]``
    (inclusive) and projects to arbitrary 3D far-field observation coordinates.

    On a uniform grid of spacing ``dx``, cell centers sit at ``(i + 0.5) * dx``
    and staggered velocity components sit on cell faces ``(i + 1) * dx``, so
    the Huygens surface ``[i0*dx, (i1+1)*dx] x [j0*dx, (j1+1)*dx] x [k0*dx, (k1+1)*dx]``
    is tiled by 6 exact, non-overlapping face patch grids where normal velocity
    is native and face pressure is the symmetric two-cell average across each face.

    Args:
        grid: Simulation :class:`UniformGrid` (or :class:`NonuniformGrid`).
        bounds: Inclusive interior cell index bounds
            ``((i0, i1), (j0, j1), (k0, k1))`` satisfying
            ``0 < i0 <= i1 < nx - 1`` along each axis.
        rho: Ambient air density in kg/m^3 (default 1.2).
        c: Speed of sound in m/s (default 343.0).
        dt: Optional timestep in seconds (automatically captured on :meth:`record`).
    """

    def __init__(
        self,
        grid: UniformGrid | NonuniformGrid,
        bounds: BoxBounds,
        *,
        rho: float = 1.2,
        c: float = 343.0,
        dt: float | None = None,
    ) -> None:
        nx, ny, nz = grid.shape
        (i0, i1), (j0, j1), (k0, k1) = bounds

        if not (0 < i0 <= i1 < nx - 1):
            raise ValueError(
                f"x-bounds {(i0, i1)} must satisfy 0 < i0 <= i1 < {nx - 1}"
            )
        if not (0 < j0 <= j1 < ny - 1):
            raise ValueError(
                f"y-bounds {(j0, j1)} must satisfy 0 < j0 <= j1 < {ny - 1}"
            )
        if not (0 < k0 <= k1 < nz - 1):
            raise ValueError(
                f"z-bounds {(k0, k1)} must satisfy 0 < k0 <= k1 < {nz - 1}"
            )

        self.grid = grid
        self.bounds: BoxBounds = (
            (int(i0), int(i1)),
            (int(j0), int(j1)),
            (int(k0), int(k1)),
        )
        self.rho = float(rho)
        self.c = float(c)
        self.dt: float | None = float(dt) if dt is not None else None

        (
            self.patch_centers,
            self.patch_normals,
            self.patch_areas,
            self._face_slices,
            self.box_min,
            self.box_max,
        ) = self._build_surface_geometry(grid, self.bounds)

        self._p_samples: list[NDArray[np.float32]] = []
        self._vn_samples: list[NDArray[np.float32]] = []
        self._p_stack_cache: NDArray[np.float32] | None = None
        self._vn_stack_cache: NDArray[np.float32] | None = None

    @classmethod
    def from_solver(
        cls,
        solver: FDTDSolver,
        *,
        bounds: BoxBounds | None = None,
        margin: int | None = None,
        pml_depth: int | None = None,
    ) -> NearFieldBox:
        """Construct a :class:`NearFieldBox` configured from an :class:`FDTDSolver`.

        When ``bounds`` is omitted, places the Huygens box ``margin`` cells
        inside the outer grid boundary (default ``pml_depth + 2``, inspecting
        any attached PML boundary if ``pml_depth`` is not given).
        """
        if bounds is None:
            if margin is None:
                inferred_pml = pml_depth
                if inferred_pml is None:
                    inferred_pml = 0
                    for boundary in getattr(solver, "_boundaries", []):
                        depth = getattr(boundary, "depth", None)
                        if isinstance(depth, int):
                            inferred_pml = max(inferred_pml, depth)
                margin = int(inferred_pml) + 2
            nx, ny, nz = solver.shape
            bounds = (
                (margin, nx - 1 - margin),
                (margin, ny - 1 - margin),
                (margin, nz - 1 - margin),
            )

        return cls(
            solver.grid,
            bounds,
            rho=float(solver.rho),
            c=float(solver.c),
            dt=float(solver.dt),
        )

    @staticmethod
    def _build_surface_geometry(
        grid: UniformGrid | NonuniformGrid,
        bounds: BoxBounds,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        dict[str, int],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Precompute patch centers, outward unit normals, and areas for all 6 faces."""
        (i0, i1), (j0, j1), (k0, k1) = bounds

        xs = np.asarray(grid.x_coords[i0 : i1 + 1], dtype=np.float64)
        ys = np.asarray(grid.y_coords[j0 : j1 + 1], dtype=np.float64)
        zs = np.asarray(grid.z_coords[k0 : k1 + 1], dtype=np.float64)

        dxs = np.asarray(grid.dx[i0 : i1 + 1], dtype=np.float64)
        dys = np.asarray(grid.dy[j0 : j1 + 1], dtype=np.float64)
        dzs = np.asarray(grid.dz[k0 : k1 + 1], dtype=np.float64)

        # Exact staggered face planes between interior boundary cell and exterior neighbor
        x_minus = 0.5 * float(grid.x_coords[i0 - 1] + grid.x_coords[i0])
        x_plus = 0.5 * float(grid.x_coords[i1] + grid.x_coords[i1 + 1])
        y_minus = 0.5 * float(grid.y_coords[j0 - 1] + grid.y_coords[j0])
        y_plus = 0.5 * float(grid.y_coords[j1] + grid.y_coords[j1 + 1])
        z_minus = 0.5 * float(grid.z_coords[k0 - 1] + grid.z_coords[k0])
        z_plus = 0.5 * float(grid.z_coords[k1] + grid.z_coords[k1 + 1])

        centers_list: list[NDArray[np.float64]] = []
        normals_list: list[NDArray[np.float64]] = []
        areas_list: list[NDArray[np.float64]] = []
        face_counts: dict[str, int] = {}

        # 1. +x and -x faces: shape (ny_b, nz_b)
        yy_x, zz_x = np.meshgrid(ys, zs, indexing="ij")
        area_x = np.outer(dys, dzs).ravel()
        n_x = area_x.size
        face_counts["x"] = n_x

        centers_list.append(
            np.column_stack([np.full(n_x, x_plus), yy_x.ravel(), zz_x.ravel()])
        )
        normals_list.append(np.tile(np.array([1.0, 0.0, 0.0]), (n_x, 1)))
        areas_list.append(area_x)

        centers_list.append(
            np.column_stack([np.full(n_x, x_minus), yy_x.ravel(), zz_x.ravel()])
        )
        normals_list.append(np.tile(np.array([-1.0, 0.0, 0.0]), (n_x, 1)))
        areas_list.append(area_x)

        # 2. +y and -y faces: shape (nx_b, nz_b)
        xx_y, zz_y = np.meshgrid(xs, zs, indexing="ij")
        area_y = np.outer(dxs, dzs).ravel()
        n_y = area_y.size
        face_counts["y"] = n_y

        centers_list.append(
            np.column_stack([xx_y.ravel(), np.full(n_y, y_plus), zz_y.ravel()])
        )
        normals_list.append(np.tile(np.array([0.0, 1.0, 0.0]), (n_y, 1)))
        areas_list.append(area_y)

        centers_list.append(
            np.column_stack([xx_y.ravel(), np.full(n_y, y_minus), zz_y.ravel()])
        )
        normals_list.append(np.tile(np.array([0.0, -1.0, 0.0]), (n_y, 1)))
        areas_list.append(area_y)

        # 3. +z and -z faces: shape (nx_b, ny_b)
        xx_z, yy_z = np.meshgrid(xs, ys, indexing="ij")
        area_z = np.outer(dxs, dys).ravel()
        n_z = area_z.size
        face_counts["z"] = n_z

        centers_list.append(
            np.column_stack([xx_z.ravel(), yy_z.ravel(), np.full(n_z, z_plus)])
        )
        normals_list.append(np.tile(np.array([0.0, 0.0, 1.0]), (n_z, 1)))
        areas_list.append(area_z)

        centers_list.append(
            np.column_stack([xx_z.ravel(), yy_z.ravel(), np.full(n_z, z_minus)])
        )
        normals_list.append(np.tile(np.array([0.0, 0.0, -1.0]), (n_z, 1)))
        areas_list.append(area_z)

        box_min = np.array([x_minus, y_minus, z_minus], dtype=np.float64)
        box_max = np.array([x_plus, y_plus, z_plus], dtype=np.float64)

        return (
            np.vstack(centers_list),
            np.vstack(normals_list),
            np.concatenate(areas_list),
            face_counts,
            box_min,
            box_max,
        )

    @property
    def n_patches(self) -> int:
        """Total number of discrete surface patches across all 6 faces."""
        return int(self.patch_areas.size)

    @property
    def n_samples(self) -> int:
        """Number of recorded timesteps."""
        return len(self._p_samples)

    def reset(self) -> None:
        """Clear all recorded time-domain surface samples."""
        self._p_samples.clear()
        self._vn_samples.clear()
        self._p_stack_cache = None
        self._vn_stack_cache = None

    def record(self, solver: FDTDSolver) -> None:
        """Capture one timestep of Huygens surface pressure and outward normal velocity."""
        if self.dt is None:
            self.dt = float(solver.dt)
        self.rho = float(solver.rho)
        self.c = float(solver.c)

        (i0, i1), (j0, j1), (k0, k1) = self.bounds
        p = solver.p
        vx = solver.vx
        vy = solver.vy
        vz = solver.vz

        n_x = self._face_slices["x"]
        n_y = self._face_slices["y"]
        n_z = self._face_slices["z"]
        total = 2 * (n_x + n_y + n_z)

        p_buf = np.empty(total, dtype=np.float32)
        vn_buf = np.empty(total, dtype=np.float32)

        idx = 0
        # +x face at x = (i1 + 1) * dx, outward n = (+1, 0, 0)
        p_buf[idx : idx + n_x] = (
            0.5 * (p[i1, j0 : j1 + 1, k0 : k1 + 1] + p[i1 + 1, j0 : j1 + 1, k0 : k1 + 1])
        ).ravel()
        vn_buf[idx : idx + n_x] = vx[i1, j0 : j1 + 1, k0 : k1 + 1].ravel()
        idx += n_x

        # -x face at x = i0 * dx, outward n = (-1, 0, 0)
        p_buf[idx : idx + n_x] = (
            0.5 * (p[i0 - 1, j0 : j1 + 1, k0 : k1 + 1] + p[i0, j0 : j1 + 1, k0 : k1 + 1])
        ).ravel()
        vn_buf[idx : idx + n_x] = (-vx[i0 - 1, j0 : j1 + 1, k0 : k1 + 1]).ravel()
        idx += n_x

        # +y face at y = (j1 + 1) * dx, outward n = (0, +1, 0)
        p_buf[idx : idx + n_y] = (
            0.5 * (p[i0 : i1 + 1, j1, k0 : k1 + 1] + p[i0 : i1 + 1, j1 + 1, k0 : k1 + 1])
        ).ravel()
        vn_buf[idx : idx + n_y] = vy[i0 : i1 + 1, j1, k0 : k1 + 1].ravel()
        idx += n_y

        # -y face at y = j0 * dx, outward n = (0, -1, 0)
        p_buf[idx : idx + n_y] = (
            0.5 * (p[i0 : i1 + 1, j0 - 1, k0 : k1 + 1] + p[i0 : i1 + 1, j0, k0 : k1 + 1])
        ).ravel()
        vn_buf[idx : idx + n_y] = (-vy[i0 : i1 + 1, j0 - 1, k0 : k1 + 1]).ravel()
        idx += n_y

        # +z face at z = (k1 + 1) * dx, outward n = (0, 0, +1)
        p_buf[idx : idx + n_z] = (
            0.5 * (p[i0 : i1 + 1, j0 : j1 + 1, k1] + p[i0 : i1 + 1, j0 : j1 + 1, k1 + 1])
        ).ravel()
        vn_buf[idx : idx + n_z] = vz[i0 : i1 + 1, j0 : j1 + 1, k1].ravel()
        idx += n_z

        # -z face at z = k0 * dx, outward n = (0, 0, -1)
        p_buf[idx : idx + n_z] = (
            0.5 * (p[i0 : i1 + 1, j0 : j1 + 1, k0 - 1] + p[i0 : i1 + 1, j0 : j1 + 1, k0])
        ).ravel()
        vn_buf[idx : idx + n_z] = (-vz[i0 : i1 + 1, j0 : j1 + 1, k0 - 1]).ravel()

        self._p_samples.append(p_buf)
        self._vn_samples.append(vn_buf)
        self._p_stack_cache = None
        self._vn_stack_cache = None

    def make_callback(self, solver: FDTDSolver) -> Callable[[int], None]:
        """Create a per-step callback suitable for ``solver.run(..., callback=...)``."""

        def _callback(_step: int) -> None:
            self.record(solver)

        return _callback

    def _get_time_histories(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return stacked ``(n_samples, n_patches)`` float32 histories."""
        if not self._p_samples:
            raise RuntimeError(
                "NearFieldBox has no recorded samples; run solver with box.record() first"
            )
        if self._p_stack_cache is None or self._vn_stack_cache is None:
            self._p_stack_cache = np.vstack(self._p_samples)
            self._vn_stack_cache = np.vstack(self._vn_samples)
        return self._p_stack_cache, self._vn_stack_cache

    def surface_spectra(
        self,
        freqs: NDArray[np.floating] | None = None,
        *,
        n_fft: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
        """Transform surface pressure and normal velocity histories to frequency domain.

        Applies the leapfrog half-step alignment factor ``exp(+i * omega * dt / 2)``
        to normal velocity so ``P(r_s, omega)`` and ``V_n(r_s, omega)`` are aligned
        at integer step instants ``t_n``.

        Args:
            freqs: Optional 1D array of target frequencies in Hz (supports
                arbitrary log-spaced frequencies via direct vectorized DFT).
                When ``None``, uses ``np.fft.rfft``.
            n_fft: Optional FFT length when ``freqs`` is ``None``.

        Returns:
            Tuple ``(freqs_hz, p_surf, vn_surf)`` where ``p_surf`` and ``vn_surf``
            have shape ``(n_freqs, n_patches)``.
        """
        if self.dt is None:
            raise RuntimeError("Timestep dt is not set on NearFieldBox")

        p_hist, vn_hist = self._get_time_histories()
        n_steps = p_hist.shape[0]
        dt = self.dt

        if freqs is None:
            fft_len = n_steps if n_fft is None else int(n_fft)
            freqs_out = np.asarray(np.fft.rfftfreq(fft_len, dt), dtype=np.float64)
            p_spec = np.asarray(np.fft.rfft(p_hist, n=fft_len, axis=0), dtype=np.complex128)
            vn_spec = np.asarray(np.fft.rfft(vn_hist, n=fft_len, axis=0), dtype=np.complex128)
        else:
            freqs_out = np.asarray(freqs, dtype=np.float64).ravel()
            if np.any(freqs_out < 0):
                raise ValueError("Frequencies must be non-negative")
            t = np.arange(n_steps, dtype=np.float64) * dt
            kernel = np.exp(
                -1j * 2.0 * np.pi * freqs_out[:, np.newaxis] * t[np.newaxis, :]
            )
            p_spec = np.asarray(kernel @ p_hist, dtype=np.complex128)
            vn_spec = np.asarray(kernel @ vn_hist, dtype=np.complex128)

        # Leapfrog half-step velocity alignment: v was recorded at t_{n - 1/2}
        omega = 2.0 * np.pi * freqs_out
        half_step_align = np.exp(0.5j * omega * dt)[:, np.newaxis]
        vn_spec = vn_spec * half_step_align

        return freqs_out, p_spec, vn_spec

    def project(
        self,
        obs_points: NDArray[np.floating],
        freqs: NDArray[np.floating] | None = None,
        *,
        n_fft: int | None = None,
        reference_spectrum: NDArray[np.complexfloating | np.floating] | None = None,
        chunk_size: int = 32,
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
        """Evaluate the 3D Kirchhoff-Helmholtz surface integral at ``obs_points``.

        Implements:
            ``P(R_obs, omega) = sum_s [ i*omega*rho_0*V_n(r_s, omega)
            + P(r_s, omega) * (i*k + 1/r) * (n_s . r_hat) ]
            * exp(-i*k*r) / (4*pi*r) * dS_s``

        Args:
            obs_points: Observation coordinates in meters, shape ``(M, 3)`` or ``(3,)``.
            freqs: Optional 1D array of frequencies in Hz. When ``None``, evaluates
                all ``rfft`` bins up to ``n_fft``.
            n_fft: Optional zero-padded FFT size when ``freqs`` is ``None``.
            reference_spectrum: Optional source spectrum ``S(omega)`` of shape
                ``(n_freqs,)`` to deconvolve/normalize the projected field.
            chunk_size: Number of frequency bins evaluated per vectorized batch.

        Returns:
            Tuple ``(freqs_hz, pressure)`` where ``freqs_hz`` has shape ``(F,)``
            and complex ``pressure`` has shape ``(M, F)``.
        """
        pts = np.asarray(obs_points, dtype=np.float64)
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"1D obs_points must have length 3, got {pts.shape}")
            pts = pts[np.newaxis, :]
        elif pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"obs_points must have shape (M, 3), got {pts.shape}")

        freqs_out, p_surf, vn_surf = self.surface_spectra(freqs=freqs, n_fft=n_fft)
        n_obs = pts.shape[0]
        n_freqs = freqs_out.size

        # Geometry vectors from surface patches (S, 3) to observation points (M, 3)
        r_vec = pts[:, np.newaxis, :] - self.patch_centers[np.newaxis, :, :]  # (M, S, 3)
        r = np.linalg.norm(r_vec, axis=2)  # (M, S)
        r_safe = np.maximum(r, 1e-12)
        n_dot_rhat = (
            np.einsum("msd,sd->ms", r_vec, self.patch_normals) / r_safe
        )  # (M, S)

        inv_4pi_r_ds = self.patch_areas[np.newaxis, :] / (4.0 * np.pi * r_safe)  # (M, S)
        inv_r = 1.0 / r_safe  # (M, S)

        p_obs = np.empty((n_obs, n_freqs), dtype=np.complex128)
        step = max(1, int(chunk_size))

        for f0 in range(0, n_freqs, step):
            f1 = min(n_freqs, f0 + step)
            f_chunk = freqs_out[f0:f1]  # (Fc,)
            omega = 2.0 * np.pi * f_chunk
            k = omega / self.c

            p_chunk = p_surf[f0:f1, :]  # (Fc, S)
            vn_chunk = vn_surf[f0:f1, :]  # (Fc, S)

            # Green's function factor exp(-i k r) * dS / (4 pi r): shape (Fc, M, S)
            phase_ds = (
                np.exp(-1j * k[:, np.newaxis, np.newaxis] * r_safe[np.newaxis, :, :])
                * inv_4pi_r_ds[np.newaxis, :, :]
            )

            # Monopole term: i * omega * rho * V_n(r_s, omega), independent of M -> (Fc, S)
            mono_s = (1j * omega * self.rho)[:, np.newaxis] * vn_chunk

            # Contribution 1: sum_s mono_s(f, s) * phase_ds(f, m, s) -> (Fc, M)
            mono_obs = np.einsum("fs,fms->fm", mono_s, phase_ds)

            # Contribution 2: sum_s P(f, s) * (i*k + 1/r) * (n . r_hat) * phase_ds
            p_n_phase = (
                p_chunk[:, np.newaxis, :]
                * n_dot_rhat[np.newaxis, :, :]
                * phase_ds
            )  # (Fc, M, S)
            dip_ik = (1j * k)[:, np.newaxis] * np.sum(p_n_phase, axis=2)  # (Fc, M)
            dip_near = np.einsum("fms,ms->fm", p_n_phase, inv_r)  # (Fc, M)

            p_obs[:, f0:f1] = (mono_obs + dip_ik + dip_near).T

        if reference_spectrum is not None:
            ref = np.asarray(reference_spectrum, dtype=np.complex128).ravel()
            if ref.size != n_freqs:
                raise ValueError(
                    f"reference_spectrum length {ref.size} does not match n_freqs {n_freqs}"
                )
            ref_mag = np.abs(ref)
            floor = max(float(np.max(ref_mag)) * 1e-12, 1e-30)
            safe_ref = np.where(ref_mag >= floor, ref, floor)
            p_obs = p_obs / safe_ref[np.newaxis, :]

        return freqs_out, p_obs


__all__ = [
    "BoxBounds",
    "NearFieldBox",
    "compute_waveform_spectrum",
]
