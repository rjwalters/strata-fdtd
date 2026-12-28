"""ANSI/CTA-2034-A (CEA-2034) Spinorama far-field loudspeaker directivity analysis.

Evaluates horizontal and vertical polar orbits around a loudspeaker's acoustic
center at a standard 2.0 m anechoic measurement sphere via :class:`FarFieldSurface`
and computes the full suite of CTA-2034 energy-averaged curves, Directivity
Indices, front-to-back ratio, and -6 dB horizontal/vertical beamwidths.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from strata_fdtd.analysis.far_field import FarFieldSurface

P_REF_PA = 20e-6


@dataclass
class SpinoramaResult:
    """Complete ANSI/CTA-2034-A Spinorama directivity dataset.

    All SPL arrays are in dB re 20 uPa and Directivity Indices (DI) are in dB.

    The SPL level is only absolute when ``absolute_spl`` is ``True``, i.e. when
    :func:`compute_spinorama` was given ``reference_spectrum``. Otherwise the
    curves are relative: their level scales with the source amplitude, the
    grid spacing and the timestep, so refining the grid shifts them. Differences
    of curves (Directivity Indices, ``front_to_back_db``) and beamwidths are
    level-independent and remain valid either way.
    """

    freqs: NDArray[np.float64]
    angles_deg: NDArray[np.float64]
    distance_m: float
    acoustic_center: tuple[float, float, float]
    forward_axis: tuple[float, float, float]
    up_axis: tuple[float, float, float]

    # Complex projected pressures, shape (n_angles, n_freqs)
    horizontal_pressure: NDArray[np.complex128]
    vertical_pressure: NDArray[np.complex128]

    # Polar orbit SPL curves, shape (n_angles, n_freqs)
    horizontal_spl_db: NDArray[np.float64]
    vertical_spl_db: NDArray[np.float64]

    # Primary CTA-2034 curves, shape (n_freqs,)
    on_axis_db: NDArray[np.float64]
    listening_window_db: NDArray[np.float64]
    early_reflections_db: NDArray[np.float64]
    sound_power_db: NDArray[np.float64]

    # Early Reflections sub-curves, shape (n_freqs,)
    floor_bounce_db: NDArray[np.float64]
    ceiling_bounce_db: NDArray[np.float64]
    front_wall_db: NDArray[np.float64]
    side_wall_db: NDArray[np.float64]
    rear_wall_db: NDArray[np.float64]

    # Directivity Indices & front/back ratio, shape (n_freqs,)
    sound_power_di_db: NDArray[np.float64]
    early_reflections_di_db: NDArray[np.float64]
    on_axis_di_db: NDArray[np.float64]
    front_to_back_db: NDArray[np.float64]

    # Full -6 dB beamwidths, shape (n_freqs,)
    horizontal_beamwidth_deg: NDArray[np.float64]
    vertical_beamwidth_deg: NDArray[np.float64]

    absolute_spl: bool


def _orthonormal_speaker_frame(
    forward_axis: tuple[float, float, float],
    up_axis: tuple[float, float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build orthonormal frame ``(f_hat, s_hat, u_hat)`` from forward and up axes."""
    f = np.asarray(forward_axis, dtype=np.float64)
    f_norm = float(np.linalg.norm(f))
    if f_norm < 1e-12:
        raise ValueError("forward_axis must be non-zero")
    f_hat = f / f_norm

    u = np.asarray(up_axis, dtype=np.float64)
    u_perp = u - float(np.dot(u, f_hat)) * f_hat
    u_norm = float(np.linalg.norm(u_perp))
    if u_norm < 1e-12:
        raise ValueError(
            f"up_axis {up_axis} cannot be collinear with forward_axis {forward_axis}"
        )
    u_hat = u_perp / u_norm

    s_hat = np.cross(u_hat, f_hat)
    s_hat /= float(np.linalg.norm(s_hat))
    return f_hat, s_hat, u_hat


def cta2034_orbit_points(
    acoustic_center: tuple[float, float, float],
    *,
    distance_m: float = 2.0,
    forward_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    angles_deg: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Generate 3D observation coordinates for horizontal and vertical polar orbits.

    Args:
        acoustic_center: ``(x, y, z)`` reference center in meters.
        distance_m: Sphere radius in meters (CTA-2034 standard is 2.0 m).
        forward_axis: Outward on-axis radiation vector (``0 deg``).
        up_axis: Vertical upward vector (``+90 deg V``).
        angles_deg: Orbit angles in degrees (default ``0, 10, ..., 350``).

    Returns:
        Tuple ``(angles_deg, horiz_points, vert_points)`` with point arrays of
        shape ``(n_angles, 3)``.
    """
    if distance_m <= 0:
        raise ValueError(f"distance_m must be positive, got {distance_m}")

    if angles_deg is None:
        angles = np.arange(0.0, 360.0, 10.0, dtype=np.float64)
    else:
        angles = np.asarray(angles_deg, dtype=np.float64).ravel()

    f_hat, s_hat, u_hat = _orthonormal_speaker_frame(forward_axis, up_axis)
    origin = np.asarray(acoustic_center, dtype=np.float64)
    rad = np.deg2rad(angles)
    cos_a = np.cos(rad)[:, np.newaxis]
    sin_a = np.sin(rad)[:, np.newaxis]

    horiz_pts = origin[np.newaxis, :] + distance_m * (
        cos_a * f_hat[np.newaxis, :] + sin_a * s_hat[np.newaxis, :]
    )
    vert_pts = origin[np.newaxis, :] + distance_m * (
        cos_a * f_hat[np.newaxis, :] + sin_a * u_hat[np.newaxis, :]
    )
    return angles, horiz_pts, vert_pts


def _angle_indices(
    angles_deg: NDArray[np.float64],
    targets_deg: list[float] | tuple[float, ...],
    tol_deg: float = 0.5,
) -> list[int]:
    """Locate orbit array indices corresponding to signed target angles in degrees."""
    indices: list[int] = []
    mod_angles = np.mod(angles_deg, 360.0)
    for target in targets_deg:
        t_mod = float(target) % 360.0
        diffs = np.abs(((mod_angles - t_mod + 180.0) % 360.0) - 180.0)
        idx = int(np.argmin(diffs))
        if diffs[idx] > tol_deg:
            raise ValueError(
                f"Required CTA-2034 angle {target} deg not present in angles_deg"
            )
        indices.append(idx)
    return indices


def cta2034_sound_power_weights(
    angles_deg: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Compute exact solid-angle Sound Power weights for the CTA-2034 orbit points.

    Each orbit step stands for one spherical zone of the CTA-2034 70-point
    sampling (horizontal and vertical orbits at 10 deg): the on-axis and rear
    points each stand for a 5 deg spherical cap shared by both orbits (weight
    / 2) and every other point stands for a polar ring shared by four points
    (+H, -H, +V, -V; weight / 4). The zone solid angles are exact, so the
    weights sum to 0.5 per orbit and 1.0 over both orbits.

    These are exact solid angles, **not** the rounded weight table printed in
    ANSI/CTA-2034-A Appendix A, which this module does not reproduce. Sound
    Power and the Directivity Indices derived from it therefore do not exactly
    match published spinoramas computed with the standard's table, while the
    curves that do not use the weights (On-Axis, Listening Window, Early
    Reflections, beamwidths, front-to-back) are unaffected. To use another
    table, pass it as ``compute_spinorama(..., sound_power_weights=...)``.

    Args:
        angles_deg: Orbit angles in degrees, spaced ``dtheta`` apart (default
            orbit ``0, 10, ..., 350``).

    Returns:
        Normalized weights ``w`` of shape ``(n_angles,)`` to apply equally
        to BOTH the horizontal orbit and vertical orbit mean-square pressures so
        that ``sum(w * |P_H|^2) + sum(w * |P_V|^2)`` integrates over the full
        ``4 * pi`` sphere (with ``sum(w) = 0.5``, total H+V weight ``= 1.0``).
    """
    angles = np.mod(np.asarray(angles_deg, dtype=np.float64).ravel(), 360.0)
    n = angles.size
    if n < 4:
        raise ValueError("angles_deg must have at least 4 angles around the orbit")

    sorted_a = np.sort(angles)
    dtheta_deg = float(np.median(np.diff(sorted_a)))
    half_step = np.deg2rad(0.5 * dtheta_deg)

    # Polar angle from forward axis in [0, pi]
    signed_deg = ((angles + 180.0) % 360.0) - 180.0
    theta = np.deg2rad(np.abs(signed_deg))

    weights = np.zeros(n, dtype=np.float64)
    for i, th in enumerate(theta):
        if th < 1e-6:
            # Front spherical cap [0, dtheta/2], shared between H(0) and V(0) -> /2
            omega_zone = 2.0 * np.pi * (1.0 - np.cos(half_step))
            weights[i] = 0.5 * (omega_zone / (4.0 * np.pi))
        elif abs(th - np.pi) < 1e-6:
            # Rear spherical cap [pi - dtheta/2, pi], shared between H(180) and V(180) -> /2
            omega_zone = 2.0 * np.pi * (1.0 - np.cos(half_step))
            weights[i] = 0.5 * (omega_zone / (4.0 * np.pi))
        else:
            # Polar ring [th - dtheta/2, th + dtheta/2] sampled by 4 points (+H, -H, +V, -V) -> /4
            th_lo = max(0.0, th - half_step)
            th_hi = min(np.pi, th + half_step)
            omega_zone = 2.0 * np.pi * (np.cos(th_lo) - np.cos(th_hi))
            weights[i] = 0.25 * (omega_zone / (4.0 * np.pi))

    total = 2.0 * float(np.sum(weights))
    if total > 0:
        weights /= total
    return weights


def _pressure_sq_to_spl_db(
    p_sq: NDArray[np.floating],
    p_ref: float = P_REF_PA,
) -> NDArray[np.float64]:
    """Convert mean-square pressure ``|P|^2`` to SPL in dB re ``p_ref``."""
    floor = (p_ref * 1e-10) ** 2
    return np.asarray(10.0 * np.log10(np.maximum(p_sq, floor) / (p_ref**2)), dtype=np.float64)


def beamwidth_deg(
    angles_deg: NDArray[np.floating],
    spl_db: NDArray[np.floating],
    *,
    threshold_db: float = -6.0,
) -> NDArray[np.float64]:
    """Compute full off-axis beamwidth (default -6 dB) vs frequency by linear interpolation.

    Walks independently along the positive (``0 -> +180 deg``) and negative
    (``0 -> -180 deg``) arcs from on-axis ``0 deg`` until the level relative to
    ``0 deg`` drops below ``threshold_db``. If the polar pattern remains above
    ``threshold_db`` all the way to ``180 deg`` (omnidirectional), returns ``360 deg``.

    Args:
        angles_deg: 1D orbit angles in degrees (e.g. ``0, 10, ..., 350``).
        spl_db: Polar SPL array of shape ``(n_angles, n_freqs)`` or ``(n_angles,)``.
        threshold_db: Relative drop threshold in dB (must be negative, default ``-6.0``).

    Returns:
        1D array of full beamwidths in degrees in ``[0, 360]``.
    """
    if threshold_db >= 0.0:
        raise ValueError(f"threshold_db must be negative, got {threshold_db}")

    angles = np.mod(np.asarray(angles_deg, dtype=np.float64).ravel(), 360.0)
    spl = np.asarray(spl_db, dtype=np.float64)
    squeeze = spl.ndim == 1
    if squeeze:
        spl = spl[:, np.newaxis]
    if spl.shape[0] != angles.size:
        raise ValueError(
            f"spl_db first dimension {spl.shape[0]} does not match angles_deg {angles.size}"
        )

    # Build monotonic positive [0..180] and negative [0..180] half-arcs
    # Include both 0 deg and 180 deg endpoints on each half-arc so an
    # omnidirectional pattern integrates to 180 + 180 = 360 deg.
    pos_angles_list: list[float] = []
    pos_rows: list[NDArray[np.float64]] = []
    neg_angles_list: list[float] = []
    neg_rows: list[NDArray[np.float64]] = []

    for ang, row in zip(angles, spl, strict=True):
        a = float(ang)
        if abs(a) < 1e-9 or abs(a - 360.0) < 1e-9:
            pos_angles_list.append(0.0)
            pos_rows.append(row)
            neg_angles_list.append(0.0)
            neg_rows.append(row)
        elif a <= 180.0 + 1e-9:
            pos_angles_list.append(min(180.0, a))
            pos_rows.append(row)
            if abs(a - 180.0) <= 1e-9:
                neg_angles_list.append(180.0)
                neg_rows.append(row)
        if a > 180.0 + 1e-9:
            neg_angles_list.append(360.0 - a)
            neg_rows.append(row)

    pos_order = np.argsort(pos_angles_list)
    pos_angles = np.asarray(pos_angles_list, dtype=np.float64)[pos_order]
    pos_spl = np.vstack(pos_rows)[pos_order, :]

    neg_order = np.argsort(neg_angles_list)
    neg_angles = np.asarray(neg_angles_list, dtype=np.float64)[neg_order]
    neg_spl = np.vstack(neg_rows)[neg_order, :]

    idx_zero = _angle_indices(angles, [0.0])[0]
    on_axis = spl[idx_zero, :]  # (F,)

    def _half_beamwidth(
        arc_angles: NDArray[np.float64],
        arc_spl: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        n_f = arc_spl.shape[1]
        rel = arc_spl - on_axis[np.newaxis, :]
        half_bw = np.full(n_f, float(arc_angles[-1]), dtype=np.float64)
        for f_idx in range(n_f):
            curve = rel[:, f_idx]
            for k in range(len(arc_angles) - 1):
                y0 = curve[k]
                y1 = curve[k + 1]
                if y0 >= threshold_db and y1 < threshold_db:
                    denom = y1 - y0
                    frac = 0.0 if abs(denom) < 1e-12 else (threshold_db - y0) / denom
                    half_bw[f_idx] = arc_angles[k] + frac * (
                        arc_angles[k + 1] - arc_angles[k]
                    )
                    break
        return half_bw

    bw = _half_beamwidth(pos_angles, pos_spl) + _half_beamwidth(neg_angles, neg_spl)
    return bw[0:1] if squeeze and bw.size == 1 else bw


def compute_spinorama(
    surface: FarFieldSurface,
    *,
    acoustic_center: tuple[float, float, float],
    distance_m: float = 2.0,
    forward_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    reference_spectrum: NDArray[np.complexfloating | np.floating] | None = None,
    p_ref: float = P_REF_PA,
    sound_power_weights: NDArray[np.floating] | None = None,
) -> SpinoramaResult:
    """Compute ANSI/CTA-2034-A Spinorama curves from a recorded :class:`FarFieldSurface`.

    Args:
        surface: Populated :class:`FarFieldSurface` after the FDTD simulation.
        acoustic_center: 3D reference coordinate ``(x, y, z)`` of the speaker's
            acoustic center in meters.
        distance_m: Far-field measurement radius in meters (default 2.0 m).
        forward_axis: Unit direction of ``0 deg`` on-axis radiation. Defaults to
            ``(0, -1, 0)``, matching ``LoudspeakerEnclosure`` ``"front"`` face.
        up_axis: Unit vertical upward vector (default ``(0, 0, 1)``).
        reference_spectrum: Optional drive spectrum ``S(omega)`` of shape
            ``(n_freqs,)`` in the convention of ``FarFieldSurface.pressure``,
            e.g. ``driver.spectrum("voltage", surface.frequencies)`` or
            ``surface.drive_spectrum(waveform)``, to normalize broadband
            pulse/chirp simulations to flat-input SPL.
            Without it the SPL curves are only relative levels (they scale with
            the source, grid spacing and timestep), a :class:`UserWarning` is
            raised and ``SpinoramaResult.absolute_spl`` is ``False``.
        p_ref: Reference sound pressure in Pa (default 20 uPa).
        sound_power_weights: Optional per-orbit-angle weights of shape
            ``(n_angles,)`` for Sound Power, applied to both orbits with the
            same ``sum(w) = 0.5`` convention as
            :func:`cta2034_sound_power_weights` (the default). Use this to
            supply the rounded ANSI/CTA-2034-A Appendix A table if you need to
            match published spinoramas.

    Returns:
        :class:`SpinoramaResult` with all CTA-2034 curves, DIs, and beamwidths.
    """
    if reference_spectrum is None:
        warnings.warn(
            "compute_spinorama() got no reference_spectrum: the SPL curves are relative "
            "levels that scale with the source amplitude, grid spacing and timestep, not "
            "absolute dB re 20 uPa (SpinoramaResult.absolute_spl is False). Directivity "
            "Indices, front_to_back_db and beamwidths are unaffected. Pass "
            "reference_spectrum=surface.drive_spectrum(waveform) for flat-input levels.",
            UserWarning,
            stacklevel=2,
        )

    angles_deg, horiz_pts, vert_pts = cta2034_orbit_points(
        acoustic_center,
        distance_m=distance_m,
        forward_axis=forward_axis,
        up_axis=up_axis,
    )
    n_angles = angles_deg.size

    # Project horizontal and vertical orbits in a single Kirchhoff-Helmholtz call
    all_pts = np.vstack([horiz_pts, vert_pts])
    freqs_out = surface.frequencies
    all_pressure = surface.pressure(all_pts).T

    if reference_spectrum is not None:
        ref = np.asarray(reference_spectrum, dtype=np.complex128).ravel()
        if ref.size != freqs_out.size:
            raise ValueError(
                f"reference_spectrum length {ref.size} does not match n_freqs {freqs_out.size}"
            )
        ref_mag = np.abs(ref)
        floor = max(float(np.max(ref_mag)) * 1e-12, 1e-30)
        safe_ref = np.where(ref_mag >= floor, ref, floor)
        all_pressure = all_pressure / safe_ref[np.newaxis, :]

    p_h = all_pressure[:n_angles, :]
    p_v = all_pressure[n_angles:, :]

    p_h_sq = np.abs(p_h) ** 2
    p_v_sq = np.abs(p_v) ** 2

    h_spl_db = _pressure_sq_to_spl_db(p_h_sq, p_ref=p_ref)
    v_spl_db = _pressure_sq_to_spl_db(p_v_sq, p_ref=p_ref)

    # On-Axis (0 deg)
    idx_0 = _angle_indices(angles_deg, [0.0])[0]
    on_axis_db = h_spl_db[idx_0, :].copy()

    # Listening Window (9 spatial points: 0, +-10 H, +-20 H, +-30 H, +-10 V)
    lw_h_idx = _angle_indices(angles_deg, [0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0])
    lw_v_idx = _angle_indices(angles_deg, [10.0, -10.0])
    lw_sq = (np.sum(p_h_sq[lw_h_idx, :], axis=0) + np.sum(p_v_sq[lw_v_idx, :], axis=0)) / 9.0
    listening_window_db = _pressure_sq_to_spl_db(lw_sq, p_ref=p_ref)

    # Early Reflections sub-curves per ANSI/CTA-2034-A Section 5.3
    floor_idx = _angle_indices(angles_deg, [-20.0, -30.0, -40.0])
    floor_sq = np.mean(p_v_sq[floor_idx, :], axis=0)
    floor_bounce_db = _pressure_sq_to_spl_db(floor_sq, p_ref=p_ref)

    ceil_idx = _angle_indices(angles_deg, [40.0, 50.0, 60.0])
    ceil_sq = np.mean(p_v_sq[ceil_idx, :], axis=0)
    ceiling_bounce_db = _pressure_sq_to_spl_db(ceil_sq, p_ref=p_ref)

    front_idx = _angle_indices(
        angles_deg, [0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0]
    )
    front_sq = np.mean(p_h_sq[front_idx, :], axis=0)
    front_wall_db = _pressure_sq_to_spl_db(front_sq, p_ref=p_ref)

    side_idx = _angle_indices(
        angles_deg,
        [40.0, -40.0, 50.0, -50.0, 60.0, -60.0, 70.0, -70.0, 80.0, -80.0],
    )
    side_sq = np.mean(p_h_sq[side_idx, :], axis=0)
    side_wall_db = _pressure_sq_to_spl_db(side_sq, p_ref=p_ref)

    rear_angles = [180.0]
    for a in range(90, 180, 10):
        rear_angles.extend([float(a), -float(a)])
    rear_idx = _angle_indices(angles_deg, rear_angles)
    rear_sq = np.mean(p_h_sq[rear_idx, :], axis=0)
    rear_wall_db = _pressure_sq_to_spl_db(rear_sq, p_ref=p_ref)

    er_sq = (floor_sq + ceil_sq + front_sq + side_sq + rear_sq) / 5.0
    early_reflections_db = _pressure_sq_to_spl_db(er_sq, p_ref=p_ref)

    # Sound Power: exact solid-angle weights (not the rounded CTA-2034-A Appendix A table), or a caller-supplied table
    if sound_power_weights is None:
        sp_w = cta2034_sound_power_weights(angles_deg)
    else:
        sp_w = np.asarray(sound_power_weights, dtype=np.float64).ravel()
        if sp_w.shape != angles_deg.shape:
            raise ValueError(
                f"sound_power_weights must have shape {angles_deg.shape} (one weight "
                f"per orbit angle), got {sp_w.shape}"
            )
    sp_weights = sp_w[:, np.newaxis]
    sp_sq = np.sum(sp_weights * p_h_sq, axis=0) + np.sum(sp_weights * p_v_sq, axis=0)
    sound_power_db = _pressure_sq_to_spl_db(sp_sq, p_ref=p_ref)

    # Directivity Indices
    sound_power_di_db = listening_window_db - sound_power_db
    early_reflections_di_db = listening_window_db - early_reflections_db
    on_axis_di_db = on_axis_db - sound_power_db

    # Front-to-back ratio (front +-30 deg window vs rear 180 +-30 deg shadow zone)
    rear_window_h = _angle_indices(
        angles_deg, [180.0, 170.0, -170.0, 160.0, -160.0, 150.0, -150.0]
    )
    rear_window_v = _angle_indices(angles_deg, [170.0, -170.0])
    rear_window_sq = (
        np.sum(p_h_sq[rear_window_h, :], axis=0)
        + np.sum(p_v_sq[rear_window_v, :], axis=0)
    ) / 9.0
    rear_window_db = _pressure_sq_to_spl_db(rear_window_sq, p_ref=p_ref)
    front_to_back_db = listening_window_db - rear_window_db

    # Horizontal & vertical -6 dB beamwidths
    h_bw = beamwidth_deg(angles_deg, h_spl_db, threshold_db=-6.0)
    v_bw = beamwidth_deg(angles_deg, v_spl_db, threshold_db=-6.0)

    return SpinoramaResult(
        freqs=freqs_out,
        angles_deg=angles_deg,
        distance_m=float(distance_m),
        acoustic_center=tuple(float(x) for x in acoustic_center),  # type: ignore[arg-type]
        forward_axis=tuple(float(x) for x in forward_axis),  # type: ignore[arg-type]
        up_axis=tuple(float(x) for x in up_axis),  # type: ignore[arg-type]
        horizontal_pressure=p_h,
        vertical_pressure=p_v,
        horizontal_spl_db=h_spl_db,
        vertical_spl_db=v_spl_db,
        on_axis_db=on_axis_db,
        listening_window_db=listening_window_db,
        early_reflections_db=early_reflections_db,
        sound_power_db=sound_power_db,
        floor_bounce_db=floor_bounce_db,
        ceiling_bounce_db=ceiling_bounce_db,
        front_wall_db=front_wall_db,
        side_wall_db=side_wall_db,
        rear_wall_db=rear_wall_db,
        sound_power_di_db=sound_power_di_db,
        early_reflections_di_db=early_reflections_di_db,
        on_axis_di_db=on_axis_di_db,
        front_to_back_db=front_to_back_db,
        horizontal_beamwidth_deg=h_bw,
        vertical_beamwidth_deg=v_bw,
        absolute_spl=reference_spectrum is not None,
    )


__all__ = [
    "P_REF_PA",
    "SpinoramaResult",
    "beamwidth_deg",
    "compute_spinorama",
    "cta2034_orbit_points",
    "cta2034_sound_power_weights",
]
