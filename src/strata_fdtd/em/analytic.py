"""Plane-wave and cylinder-scattering solutions, and measurement helpers for checking the electromagnetic solver.

All functions use the engineering time convention ``exp(+i w t)``, with a
wave travelling towards +x written ``exp(i (w t - k x))``, so a lossy medium
has a negative imaginary refractive index and the transmission through a
thickness d carries the phase ``exp(-i k d)``.

Example:
    >>> from strata_fdtd.em.analytic import fresnel_coefficients
    >>> fresnel_coefficients(1.0, 1.5)
    (-0.2+0j, 0.8+0j)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import h2vp, hankel2, jv, jve, jvp

from .materials import C_0


def numerical_wavenumber(
    omega: float | NDArray[np.floating], dx: float, dt: float, c: float
) -> float | NDArray[np.float64]:
    """Wavenumber of the staggered leapfrog scheme on a grid of spacing ``dx``.

    A plane wave resolves exactly when
    ``sin(k dx / 2) = (dx / c dt) sin(w dt / 2)``; the answer differs from
    ``w / c`` by the numerical dispersion, and is what the solver actually
    propagates.
    """
    omega = np.asarray(omega, dtype=float)
    argument = np.clip(dx / (c * dt) * np.sin(omega * dt / 2), -1.0, 1.0)
    return 2.0 / dx * np.arcsin(argument)


def discrete_fresnel_coefficients(k1, k2):
    """Normal-incidence coefficients of the leapfrog scheme itself.

    With ``k1`` and ``k2`` the numerical wavenumbers of two non-dispersive
    media of equal permeability times ``dx``, a plane wave meeting their interface reflects and
    transmits exactly these fractions (they tend to the Fresnel coefficients as
    ``dx`` tends to zero). The interface sits half a cell before the first
    node with the second medium.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.sin((k1 - k2) / 2) / np.sin((k1 + k2) / 2),
            np.sin(k1) / np.sin((k1 + k2) / 2),
        )


def fresnel_coefficients(n1, n2):
    """Normal-incidence reflection and transmission of E from medium 1 into 2.

    ``r = (n1 - n2) / (n1 + n2)``, ``t = 2 n1 / (n1 + n2)``, with complex
    refractive indices allowed. The two media must have the same permeability:
    in general the coefficients depend on the wave impedances, not the indices.
    """
    n1, n2 = np.asarray(n1, dtype=complex), np.asarray(n2, dtype=complex)
    return (n1 - n2) / (n1 + n2), 2.0 * n1 / (n1 + n2)


def slab_coefficients(n0, n1, n2, phase):
    """Reflection and transmission of E through a slab of index ``n1``.

    ``phase`` is ``exp(-i k1 d)`` for the propagation through the slab's
    thickness d; ``n0`` and ``n2`` are the media on either side. The result
    is the two-interface sum of the Fresnel coefficients, so it too assumes
    the same permeability in all three media.
    """
    r01, t01 = fresnel_coefficients(n0, n1)
    r12, t12 = fresnel_coefficients(n1, n2)
    p = np.asarray(phase, dtype=complex) ** 2
    r = (r01 + r12 * p) / (1.0 + r01 * r12 * p)
    t = t01 * t12 * np.asarray(phase, dtype=complex) / (1.0 + r01 * r12 * p)
    return r, t


def cylinder_scattering(k, radius: float, index, r, theta, polarization: str):
    """Field scattered by an infinite circular cylinder hit broadside by a plane wave.

    The wave has wavenumber ``k`` in the surrounding medium and travels towards
    ``theta = 0``; ``index`` is the cylinder's refractive index relative to
    that medium (complex with ``Im <= 0`` for loss), and both are non-magnetic.
    ``polarization`` names the field along the cylinder's axis: ``"TM"`` for E
    (the returned field is E_z) or ``"TE"`` for H (it is H_z).

    Returns the complex total minus incident field at the points ``(r, theta)``,
    inside or outside, as a multiple of the incident field on the axis. The
    incident field there is ``exp(-i k r cos(theta))``.

    Example:
        >>> ratio = cylinder_scattering(209.6, 10e-3, 2.0, 30e-3, np.pi, "TM")
    """
    if polarization not in ("TM", "TE"):
        raise ValueError(f"polarization must be 'TM' or 'TE', got {polarization!r}")
    r, theta = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(theta, dtype=float))
    x = k * radius
    # The orders that matter are set by the size outside, k radius, whatever the
    # index (Wiscombe's rule with some margin). Going further only overflows
    # the Hankel functions.
    n = np.arange(int(np.ceil(abs(x) + 4 * abs(x) ** (1 / 3))) + 10)
    J, dJ, H, dH = jv(n, x), jvp(n, x), hankel2(n, x), h2vp(n, x)
    # Inside, J_n grows as exp(|Im z|) and overflows in a very lossy cylinder, so
    # take it exponentially scaled. The scale cancels in ``scattered``.
    z = index * x
    Jm, dJm = jve(n, z), (jve(n - 1, z) - jve(n + 1, z)) / 2
    # Continuity of the axial field and of its radial derivative, the latter
    # divided by mu (TM) or by epsilon (TE).
    ratio = index if polarization == "TM" else 1.0 / index
    denominator = dH * Jm - ratio * H * dJm
    scattered = -(dJ * Jm - ratio * J * dJm) / denominator
    interior = (J * dH - dJ * H) / denominator

    weight = np.where(n == 0, 1, 2) * (-1j) ** n
    angular = np.cos(np.multiply.outer(theta, n))
    outside = r >= radius
    far = np.where(outside, r, radius)
    near = np.where(outside, 0.0, r)
    exterior = (weight * scattered * hankel2(n, k * far[..., None]) * angular).sum(axis=-1)
    z_near = index * k * near[..., None]
    # What is left of the two scales, at most 1 inside the cylinder.
    growth = np.exp(np.abs(np.imag(z_near)) - np.abs(np.imag(z)))
    transmitted = (weight * interior * jve(n, z_near) * growth * angular).sum(axis=-1)
    incident = np.exp(-1j * k * near * np.cos(theta))
    return np.where(outside, exterior, transmitted - incident)[()]


def spectrum(samples: NDArray[np.floating], dt: float):
    """One-sided amplitude spectrum of a real record and its frequencies in Hz."""
    samples = np.asarray(samples, dtype=float)
    half = slice(0, len(samples) // 2)
    return np.fft.fftfreq(len(samples), dt)[half], np.fft.fft(samples)[half]


def measure_slab(
    solver,
    probe_before,
    probe_after,
    reference_before,
    reference_after,
    *,
    front: float,
    thickness: float | None,
    index=None,
    component: int = 2,
):
    """Reflection and transmission spectra of a slab from two runs of one pulse.

    ``probe_*`` are ``Probe`` objects in the run with the slab and
    ``reference_*`` the same probes in a run without it (the incident wave);
    ``component`` is the electric field component they are read in (2 is z).
    ``front`` is the position of the slab's front face in metres: half a cell
    before its first cell, where the scheme puts the interface. With
    ``thickness`` the slab ends that far behind the front and the wave beyond
    travels in the reference medium; with ``thickness=None`` the medium fills
    the rest of the grid and ``index`` gives its absolute complex refractive
    index (relative to vacuum, as ``Dielectric.refractive_index`` returns) at
    the returned angular frequencies; the reference medium is the solver's
    background. Phases the waves gather between probes
    and faces are removed with the scheme's own wavenumber.

    Returns ``(frequencies, r, t)``, ``r`` referred to the front face and ``t``
    to the far face of the slab.

    Example:
        >>> frequencies, r, t = measure_slab(solver, p1, p2, r1, r2,  # doctest: +SKIP
        ...     front=49.5 * dx, thickness=20 * dx)
    """
    dt = probe_before.t[1] - probe_before.t[0]
    freqs, total_before = spectrum(probe_before.E[:, component], dt)
    _, total_after = spectrum(probe_after.E[:, component], dt)
    _, incident_before = spectrum(reference_before.E[:, component], dt)
    _, incident_after = spectrum(reference_after.E[:, component], dt)
    omega = 2 * np.pi * freqs
    dx = solver.dx

    def wavenumber(n):
        return numerical_wavenumber(omega, dx, dt, C_0 / n.real) + 1j * omega * n.imag / C_0

    k0 = wavenumber(solver.background.refractive_index(omega))
    before = probe_before.cell[0] * dx
    after = probe_after.cell[0] * dx
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (total_before - incident_before) / incident_before * np.exp(-2j * k0 * (before - front))
        if thickness is None:
            k1 = wavenumber(np.asarray(index))
            t = total_after / incident_after * np.exp(-1j * (k0 - k1) * (after - front))
        else:
            t = total_after / incident_after * np.exp(-1j * k0 * thickness)
    return freqs, r, t
