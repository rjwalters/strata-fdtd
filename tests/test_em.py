"""The electromagnetic solver against plane-wave solutions.

A pulse from a current sheet is recorded with and without a slab in the grid;
the ratio of the two spectra is the reflection, and the ratio at a probe beyond
the slab is the transmission. These are compared with Fresnel's formulas, and
with the exact solution of the difference scheme, which is known for two
non-dispersive media.

Every test runs once on each backend.
"""

import numpy as np
import pytest

from strata_fdtd.core.solver import has_native_kernels
from strata_fdtd.em import (
    C_0,
    EMPML,
    ETA_0,
    VACUUM,
    WATER,
    CurrentSheet,
    DebyePole,
    Dielectric,
    ElectricDipole,
    EMFDTDSolver,
    GaussianPulse,
    LorentzPole,
)
from strata_fdtd.em.analytic import (
    discrete_fresnel_coefficients,
    fresnel_coefficients,
    measure_slab,
    numerical_wavenumber,
    slab_coefficients,
    spectrum,
)

F0 = 10e9


@pytest.fixture(autouse=True, params=["python", "native"])
def backend(request, monkeypatch):
    """Make the backend the default of every solver built in the test."""
    if request.param == "native" and not has_native_kernels():
        pytest.skip("Native kernels not available")
    init = EMFDTDSolver.__init__

    def init_with_backend(self, *args, **kwargs):
        init(self, *args, backend=request.param, **kwargs)
        assert self.using_native == (request.param == "native")

    monkeypatch.setattr(EMFDTDSolver, "__init__", init_with_backend)
    return request.param



def pulse_grid(cells_per_wavelength=40, courant=0.95):
    """A 1D grid of 30 wavelengths with a sheet source and a PML."""
    dx = C_0 / F0 / cells_per_wavelength
    n = 30 * cells_per_wavelength
    solver = EMFDTDSolver(shape=(n, 1, 1), resolution=dx, courant=courant)
    solver.add_boundary(EMPML(depth=10))
    solver.add_source(CurrentSheet("z", "x", 20 * dx, GaussianPulse(F0, bandwidth=F0)))
    return solver


def reflection(material, cells=None, cells_per_wavelength=40, courant=0.95):
    """``(frequencies, r, t, solver)`` for a slab of ``material`` ``cells`` thick
    at 20 wavelengths, or for a half-space filling the rest of the grid when
    ``cells`` is None."""
    reference = pulse_grid(cells_per_wavelength, courant)
    measured = pulse_grid(cells_per_wavelength, courant)
    front = 20 * cells_per_wavelength
    before = (front - 5 * cells_per_wavelength) * reference.dx
    depth = cells + 5 * cells_per_wavelength if cells is not None else cells_per_wavelength
    after = (front + depth) * reference.dx
    ref_probes = [reference.add_probe("before", (before,)), reference.add_probe("after", (after,))]
    probes = [measured.add_probe("before", (before,)), measured.add_probe("after", (after,))]
    mask = np.zeros(measured.shape, bool)
    if cells is None:
        mask[front:] = True
    else:
        mask[front : front + cells] = True
    measured.set_material(material, mask)
    reference.run(duration=1.5 * 30 / F0)
    measured.run(duration=1.5 * 30 / F0)
    index = material.refractive_index(2 * np.pi * np.fft.fftfreq(len(probes[0].t), measured.dt))
    index = index[: len(index) // 2]
    freqs, r, t = measure_slab(
        measured,
        *probes,
        *ref_probes,
        front=(front - 0.5) * measured.dx,
        thickness=None if cells is None else cells * measured.dx,
        index=index,
    )
    return freqs, r, t, measured


def in_band(freqs, low=0.5, high=1.2):
    return (freqs > low * F0) & (freqs < high * F0)


# =============================================================================
# Grid and timestep
# =============================================================================


@pytest.mark.parametrize("shape,live", [((100, 1, 1), 1), ((100, 50, 1), 2), ((40, 30, 20), 3)])
def test_timestep_follows_the_cfl_condition(shape, live):
    solver = EMFDTDSolver(shape=shape, resolution=2e-3, courant=0.9)
    assert solver.dt == pytest.approx(0.9 * 2e-3 / (C_0 * np.sqrt(live)))


def test_faster_medium_lowers_the_timestep_and_only_before_use():
    solver = EMFDTDSolver(shape=(100, 1, 1), resolution=1e-3)
    eps_r = 0.5
    solver.set_material(Dielectric("fast", eps_r=eps_r), np.ones(solver.shape, bool))
    assert solver.dt == pytest.approx(0.95 * 1e-3 * np.sqrt(eps_r) / C_0)
    solver.step()
    with pytest.raises(RuntimeError, match="before stepping"):
        solver.set_material(Dielectric("faster", eps_r=0.2), np.ones(solver.shape, bool))


def test_interface_of_equal_speed_media_is_stable():
    """eps of one side pairs with mu of the other across the interface."""
    solver = EMFDTDSolver(
        shape=(64, 1, 1), resolution=1e-3, background=Dielectric("e", eps_r=4.0)
    )
    mask = np.zeros(solver.shape, bool)
    mask[32:] = True
    solver.set_material(Dielectric("m", mu_r=4.0), mask)
    assert solver.dt == pytest.approx(0.95 * 1e-3 / C_0)
    solver.add_source(ElectricDipole("z", (32e-3,), lambda t: float(t < solver.dt)))
    solver.step()
    initial = np.abs(solver.E).max()
    for _ in range(3000):
        solver.step()
        assert np.abs(solver.E).max() < 3 * initial


def test_refused_material_leaves_the_solver_unchanged():
    solver = EMFDTDSolver(shape=(100, 1, 1), resolution=1e-3)
    solver.add_boundary(EMPML())
    everywhere = np.ones(solver.shape, bool)
    eps, ids, dt = solver.eps.copy(), solver._material_id.copy(), solver.dt
    with pytest.raises(RuntimeError, match="smaller timestep"):
        solver.set_material(Dielectric("fast", eps_r=0.5), everywhere)
    np.testing.assert_array_equal(solver.eps, eps)
    np.testing.assert_array_equal(solver._material_id, ids)
    assert solver.dt == dt
    solver.step()
    with pytest.raises(RuntimeError, match="before stepping"):
        solver.set_material(VACUUM, ~everywhere)
    solver.reset()
    solver.set_material(Dielectric("glass", eps_r=2.0), everywhere)


@pytest.mark.parametrize(
    "material",
    [
        Dielectric("conductor", sigma=1.0),
        Dielectric("debye", poles=(DebyePole(2.0, 1e-11),)),
    ],
)
def test_dispersive_background_matches_filling_the_grid(material):
    def run(**kwargs):
        solver = EMFDTDSolver(shape=(32, 1, 1), resolution=1e-3, **kwargs)
        if not kwargs:
            solver.set_material(material, np.ones(solver.shape, bool))
        solver.add_source(ElectricDipole("x", (16e-3,), lambda t: float(t < solver.dt)))
        solver.run(steps=21)
        return solver.E

    filled = run()
    np.testing.assert_allclose(run(background=material), filled, rtol=1e-12)
    assert np.abs(filled).max() > 0


@pytest.mark.parametrize(
    "make",
    [
        lambda: DebyePole(1.0, -1e-11),
        lambda: DebyePole(1.0, 0.0),
        lambda: DebyePole(np.nan, 1e-11),
        lambda: LorentzPole(1.0, 1e11, -1e10),
        lambda: LorentzPole(1.0, -1e11, 1e10),
        lambda: LorentzPole(1.0, np.inf, 1e10),
        lambda: Dielectric(sigma=np.nan),
    ],
)
def test_unphysical_parameters_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_cell_lookup_puts_exact_positions_in_their_cell():
    solver = EMFDTDSolver(shape=(600, 1, 1), resolution=C_0 / F0 / 20)
    assert all(solver.cell((i * solver.dx,)) == (i, 0, 0) for i in range(600))
    assert solver.cell((0.7 * solver.dx,)) == (0, 0, 0)
    assert solver.cell((1e9,)) == (599, 0, 0)


def test_invalid_setup_is_refused():
    with pytest.raises(ValueError, match="positive"):
        EMFDTDSolver(shape=(0, 1, 1), resolution=1e-3)
    with pytest.raises(ValueError):
        EMFDTDSolver(shape=(10, 10, 10), resolution=1e-3, courant=1.2)
    with pytest.raises(ValueError, match="at least one axis"):
        EMFDTDSolver(shape=(1, 1, 1), resolution=1e-3)
    with pytest.raises(ValueError, match="amplify"):
        Dielectric("gain", poles=(LorentzPole(-0.5, 2e9, 1e8),))
    with pytest.raises(ValueError, match="across"):
        CurrentSheet("x", "x", 0.0, GaussianPulse(F0)).bind(
            EMFDTDSolver(shape=(10, 1, 1), resolution=1e-3)
        )


# =============================================================================
# Plane waves in vacuum
# =============================================================================


def test_plane_wave_is_the_source_waveform_travelling_at_c():
    dx = C_0 / F0 / 40
    solver = EMFDTDSolver(shape=(800, 1, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    waveform = GaussianPulse(F0, bandwidth=F0)
    solver.add_source(CurrentSheet("z", "x", 100 * dx, waveform))
    probe = solver.add_probe("probe", (600 * dx,))
    solver.run(duration=20e-9)

    expected = -0.5 * ETA_0 * dx * waveform(probe.t - 500 * dx / C_0)
    measured = probe.E[:, 2]
    pulse = np.abs(expected) > 0.01 * np.abs(expected).max()
    rms = np.sqrt(np.mean((measured[pulse] - expected[pulse]) ** 2))
    assert rms < 0.01 * np.abs(expected).max()
    assert np.sum(measured * expected) / np.sum(expected**2) == pytest.approx(1.0, abs=0.01)

    lag = np.argmax(np.correlate(measured, expected, mode="full")) - (len(expected) - 1)
    assert lag == 0


def test_plane_wave_impedance_is_that_of_vacuum():
    dx = C_0 / F0 / 20
    solver = EMFDTDSolver(shape=(400, 1, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    solver.add_source(CurrentSheet("z", "x", 50 * dx, GaussianPulse(F0, bandwidth=F0)))
    probe = solver.add_probe("probe", (250 * dx,))
    solver.run(duration=20e-9)
    impedance = np.sqrt(np.sum(probe.E[:, 2] ** 2) / np.sum(probe.H[:, 1] ** 2))
    assert impedance == pytest.approx(ETA_0, rel=0.005)
    assert np.sign(probe.E[np.argmax(np.abs(probe.E[:, 2])), 2]) == -np.sign(
        probe.H[np.argmax(np.abs(probe.H[:, 1])), 1]
    )
    assert np.abs(probe.E[:, :2]).max() == 0
    assert np.abs(probe.H[:, [0, 2]]).max() == 0


def test_h_at_t_lines_up_with_the_earlier_samples():
    dx = C_0 / F0 / 20
    solver = EMFDTDSolver(shape=(400, 1, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    solver.add_source(CurrentSheet("z", "x", 50 * dx, GaussianPulse(F0, bandwidth=F0)))
    left = solver.add_probe("left", (250 * dx,))
    right = solver.add_probe("right", (251 * dx,))
    solver.run(duration=10e-9)
    # Hy sits half a cell beyond Ez, so bring E to the same point
    E = 0.5 * (left.E[:, 2] + right.E[:, 2])
    H = -ETA_0 * left.H_at_t[:, 1]
    assert np.abs(H - E[:-1]).max() < 0.1 * np.abs(H - E[1:]).max()


def test_pml_absorbs_a_pulse():
    dx = C_0 / F0 / 20
    solver = EMFDTDSolver(shape=(400, 1, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    solver.add_source(CurrentSheet("z", "x", 50 * dx, GaussianPulse(F0, bandwidth=F0)))
    probe = solver.add_probe("probe", (250 * dx,))
    solver.run(duration=80e-9)
    signal = np.abs(probe.E[:, 2])
    gone = probe.t > probe.t[np.argmax(signal)] + 2e-9
    assert signal[gone].max() < 1e-3 * signal.max()


def test_pml_on_a_2d_grid_absorbs_a_cylindrical_wave():
    dx = C_0 / F0 / 20
    n = 120
    solver = EMFDTDSolver(shape=(n, n, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    centre = (n // 2 * dx, n // 2 * dx)
    solver.add_source(ElectricDipole("z", centre, GaussianPulse(F0, bandwidth=F0)))
    probe = solver.add_probe("probe", (centre[0], (n // 2 + 30) * dx))
    energies = []
    for _ in range(1500):
        solver.step()
        energies.append(solver.compute_energy())
    peak = int(np.argmax(energies))
    assert energies[-1] < 1e-4 * energies[peak]
    signal = np.abs(probe.E[:, 2])
    assert signal[probe.t > 2.5e-9].max() < 1e-4 * signal.max()
    assert np.isfinite(solver.E).all()


# =============================================================================
# Dielectric interfaces
# =============================================================================


@pytest.mark.parametrize("eps_r", [2.25, 4.0])
def test_half_space_matches_fresnel_and_the_scheme(eps_r):
    freqs, r, t, solver = reflection(Dielectric("glass", eps_r=eps_r), cells=None)
    band = in_band(freqs)
    n = np.sqrt(eps_r)
    r_fresnel, t_fresnel = fresnel_coefficients(np.ones_like(freqs), n)
    np.testing.assert_allclose(r[band], r_fresnel[band], atol=0.01)
    np.testing.assert_allclose(t[band], t_fresnel[band], atol=0.01)

    omega = 2 * np.pi * freqs
    k0 = numerical_wavenumber(omega, solver.dx, solver.dt, C_0) * solver.dx
    k1 = numerical_wavenumber(omega, solver.dx, solver.dt, C_0 / n) * solver.dx
    r_scheme, t_scheme = discrete_fresnel_coefficients(k0, k1)
    np.testing.assert_allclose(r[band], r_scheme[band], atol=2e-3)
    np.testing.assert_allclose(t[band], t_scheme[band], atol=2e-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        flux = np.sin(k1) / np.sin(k0)
    np.testing.assert_allclose(
        np.abs(r[band]) ** 2 + flux[band] * np.abs(t[band]) ** 2, 1.0, atol=0.01
    )


@pytest.mark.parametrize("eps_r,cells", [(2.25, 20), (4.0, 10), (4.0, 20)])
def test_slab_matches_the_airy_formula(eps_r, cells):
    freqs, r, t, solver = reflection(Dielectric("slab", eps_r=eps_r), cells=cells)
    band = in_band(freqs)
    n = np.sqrt(eps_r)
    thickness = cells * solver.dx
    r_airy, t_airy = slab_coefficients(
        1.0, n, 1.0, np.exp(-1j * 2 * np.pi * freqs * n * thickness / C_0)
    )
    np.testing.assert_allclose(r[band], r_airy[band], atol=0.04)
    np.testing.assert_allclose(t[band], t_airy[band], atol=0.04)
    np.testing.assert_allclose(np.abs(r[band]) ** 2 + np.abs(t[band]) ** 2, 1.0, atol=0.02)


@pytest.mark.parametrize("component", ["z", "y"])
def test_slab_in_a_2d_grid(component):
    """The same 20-cell slab on a (nx, 8, 1) grid, for both 2D polarisations."""
    cells_per_wavelength = 40
    dx = C_0 / F0 / cells_per_wavelength
    front = 20 * cells_per_wavelength
    cells = 20
    x_before = (front - 5 * cells_per_wavelength) * dx
    x_after = (front + cells + 5 * cells_per_wavelength) * dx
    shape = (30 * cells_per_wavelength, 8, 1)
    middle = (shape[1] // 2 + 0.5) * dx

    def run(material=None):
        solver = EMFDTDSolver(shape=shape, resolution=dx)
        solver.add_boundary(EMPML(depth=3))
        solver.add_source(CurrentSheet(component, "x", 20 * dx, GaussianPulse(F0, bandwidth=F0)))
        probes = [
            solver.add_probe("before", (x_before, middle)),
            solver.add_probe("after", (x_after, middle)),
        ]
        if material is not None:
            mask = np.zeros(shape, bool)
            mask[front : front + cells] = True
            solver.set_material(material, mask)
        solver.run(duration=1.5 * 30 / F0)
        return solver, probes

    reference, ref_probes = run()
    measured, probes = run(Dielectric("slab", eps_r=4.0))
    freqs, r, t = measure_slab(
        measured,
        *probes,
        *ref_probes,
        front=(front - 0.5) * dx,
        thickness=cells * dx,
        component={"z": 2, "y": 1}[component],
    )
    band = in_band(freqs, high=1.0)
    thickness = cells * dx
    r_airy, t_airy = slab_coefficients(
        1.0, 2.0, 1.0, np.exp(-1j * 2 * np.pi * freqs * 2 * thickness / C_0)
    )
    np.testing.assert_allclose(r[band], r_airy[band], atol=0.06)
    np.testing.assert_allclose(t[band], t_airy[band], atol=0.06)


def cavity_peaks(shape, duration, fmax):
    """Resonance frequencies of a conducting box, from a dipole pulse ringing in it,
    with the source and probe off every symmetry plane so that they couple to
    as many modes as possible."""
    dx = C_0 / F0 / 20
    solver = EMFDTDSolver(shape=shape, resolution=dx)
    source = tuple(0.37 * n * dx for n in shape)
    probe = tuple(0.42 * n * dx for n in shape)
    solver.add_source(ElectricDipole("z", source, GaussianPulse(F0, bandwidth=F0)))
    probe = solver.add_probe("probe", probe)
    solver.run(duration=duration)
    signal = probe.E[:, 2]
    signal = (signal - signal.mean()) * np.hanning(len(signal))
    amplitude = np.log(np.abs(np.fft.rfft(signal)) + 1e-300)
    freqs, step = (
        np.fft.rfftfreq(len(signal), solver.dt),
        np.fft.rfftfreq(len(signal), solver.dt)[1],
    )
    below = amplitude[freqs < fmax]
    peaks = []
    for i in range(1, len(freqs) - 1):
        is_peak = amplitude[i] > amplitude[i - 1] and amplitude[i] > amplitude[i + 1]
        if is_peak and 0.5e9 < freqs[i] < fmax and amplitude[i] > below.max() - 4.0:
            curvature = amplitude[i - 1] - 2 * amplitude[i] + amplitude[i + 1]
            peaks.append(freqs[i] + 0.5 * step * (amplitude[i - 1] - amplitude[i + 1]) / curvature)
    return np.array(peaks), dx


def test_conducting_box_resonates_at_half_wave_modes():
    """A 60-cell 1D box: the PEC faces are n dx apart, so the modes are m c / (2 n dx)."""
    peaks, dx = cavity_peaks((60, 1, 1), duration=40e-9, fmax=12e9)
    assert len(peaks) >= 3
    modes = np.arange(1, 13) * C_0 / (2 * 60 * dx)
    for peak in peaks:
        assert np.min(np.abs(modes - peak) / modes) < 0.003


def test_3d_box_resonates_at_its_modes():
    shape = (30, 20, 15)
    peaks, dx = cavity_peaks(shape, duration=10e-9, fmax=12e9)
    assert len(peaks) >= 5
    modes = [
        C_0 / 2 * np.sqrt((m / shape[0]) ** 2 + (n / shape[1]) ** 2 + (p / shape[2]) ** 2) / dx
        for m in range(5)
        for n in range(5)
        for p in range(5)
        if (m, n, p) != (0, 0, 0)
    ]
    modes = np.array(modes)
    for peak in peaks:
        assert np.min(np.abs(modes - peak) / modes) < 0.01


# =============================================================================
# Conducting and dispersive media
# =============================================================================


def test_conducting_half_space():
    freqs, r, _, _ = reflection(Dielectric("lossy", eps_r=2.0, sigma=1e-3), cells=None)
    band = in_band(freqs)
    material = Dielectric("lossy", eps_r=2.0, sigma=1e-3)
    n = material.refractive_index(2 * np.pi * freqs)
    r_exact = (1 - n) / (1 + n)
    np.testing.assert_allclose(r[band], r_exact[band], atol=0.005)


def test_debye_half_space():
    material = Dielectric("relaxing", eps_r=2.0, poles=(DebyePole(2.0, 1 / (2 * np.pi * 5e9)),))
    freqs, r, t, _ = reflection(material, cells=None)
    band = in_band(freqs)
    n = material.refractive_index(2 * np.pi * freqs)
    r_exact, t_exact = fresnel_coefficients(np.ones_like(freqs), n)
    np.testing.assert_allclose(r[band], r_exact[band], atol=0.01)
    assert np.abs(np.abs(t[band]) / np.abs(t_exact[band]) - 1).max() < 0.05


def test_lorentz_half_space():
    material = Dielectric(
        "resonant", eps_r=2.0, poles=(LorentzPole(1.5, 2 * np.pi * 8e9, 2 * np.pi * 1e9),)
    )
    freqs, r, _, _ = reflection(material, cells=None)
    band = in_band(freqs)
    n = material.refractive_index(2 * np.pi * freqs)
    assert n[band].real.min() < 1 < n[band].real.max()
    r_exact = (1 - n) / (1 + n)
    np.testing.assert_allclose(r[band], r_exact[band], atol=0.03)


def test_several_poles_and_conductivity_together():
    material = Dielectric(
        "mixed",
        eps_r=2.0,
        sigma=1e-4,
        poles=(LorentzPole(1.0, 2 * np.pi * 12e9, 2 * np.pi * 3e9), DebyePole(1.5, 2e-11)),
    )
    freqs, r, _, _ = reflection(material, cells=None)
    band = in_band(freqs)
    n = material.refractive_index(2 * np.pi * freqs)
    r_exact = (1 - n) / (1 + n)
    np.testing.assert_allclose(r[band], r_exact[band], atol=0.03)


def test_material_permittivity_follows_its_poles():
    assert WATER.refractive_index(0).real == pytest.approx(np.sqrt(78.4))
    assert WATER.refractive_index(1e15).real == pytest.approx(np.sqrt(5.2))
    conductor = Dielectric("conductor", sigma=1.0)
    assert conductor.permittivity(1e6).imag == pytest.approx(-1e-6)
    assert WATER.is_dispersive and conductor.is_dispersive
    assert not VACUUM.is_dispersive


# =============================================================================
# Energy and sources
# =============================================================================


def test_closed_lossless_box_keeps_its_energy():
    dx = C_0 / F0 / 20
    shape = (40, 32, 24)
    solver = EMFDTDSolver(shape=shape, resolution=dx)
    # TM110: Ez sits on integer nodes in x and y, zero on the conducting faces
    mode = np.sin(np.pi * np.arange(shape[0]) / shape[0])[:, None, None]
    mode = mode * np.sin(np.pi * np.arange(shape[1]) / shape[1])[None, :, None]
    solver.E[2] = mode
    solver.D[:] = solver.eps * solver.E
    initial = solver.compute_energy()
    solver.step()
    assert solver.compute_energy() == pytest.approx(initial, rel=0.05)
    energies = []
    for _ in range(300):
        for _ in range(10):
            solver.step()
        energies.append(solver.compute_energy())
    energies = np.array(energies)
    first, last = energies[:150].mean(), energies[-150:].mean()
    assert last == pytest.approx(first, rel=0.005)
    np.testing.assert_allclose(energies, initial, rtol=0.05)


def test_materials_never_add_energy():
    dx = C_0 / F0 / 20
    shape = (16, 12, 10)
    rng = np.random.default_rng(1)
    solver = EMFDTDSolver(shape=shape, resolution=dx)
    solver.set_material(WATER, rng.random(shape) < 0.5)
    solver.set_material(Dielectric("c", sigma=1e-3), rng.random(shape) < 0.5)
    solver.set_material(
        Dielectric("l", poles=(LorentzPole(1.0, 2e10, 1e9),)), rng.random(shape) < 0.5
    )
    for c in range(3):
        inside = solver._e_interior[c]
        solver.E[c][inside] = rng.standard_normal(solver.E[c][inside].shape)
    solver.D[:] = solver.eps * solver.E
    energies = []
    for _ in range(3000):
        solver.step()
        energies.append(solver.compute_energy())
    energies = np.array(energies)
    assert np.isfinite(energies).all()
    assert energies[-500:].mean() < 0.9 * energies[:100].mean()


@pytest.mark.parametrize("component", ["z", "x"])
def test_line_source_in_2d_spreads_cylindrically(component):
    dx = C_0 / F0 / 20
    n = 120
    solver = EMFDTDSolver(shape=(n, n, 1), resolution=dx)
    solver.add_boundary(EMPML(depth=10))
    centre = n // 2 * dx
    solver.add_source(ElectricDipole(component, (centre, centre), GaussianPulse(F0, bandwidth=F0)))
    near = solver.add_probe("near", (centre, centre + 20 * dx))
    far = solver.add_probe("far", (centre, centre + 40 * dx))
    solver.run(duration=3e-9)
    near_energy = np.sum(near.E**2) + ETA_0**2 * np.sum(near.H**2)
    far_energy = np.sum(far.E**2) + ETA_0**2 * np.sum(far.H**2)
    assert np.sqrt(near_energy / far_energy) == pytest.approx(np.sqrt(2), rel=0.05)
    others = [0, 1] if component == "z" else [2]
    assert np.abs(solver.E[others]).max() == 0


def test_current_sheet_lies_on_its_own_axis():
    shape = (9, 8, 7)
    for a, axis in enumerate("xyz"):
        solver = EMFDTDSolver(shape=shape, resolution=1e-3)
        component = "xyz"[(a + 1) % 3]
        solver.add_source(CurrentSheet(component, axis, 4e-3, lambda t: 1.0, width=3e-3))
        solver.step()
        driven = np.nonzero(solver.D[(a + 1) % 3])
        assert set(driven[a]) == {4}
        # the beam falls off along both transverse axes
        plane = np.abs(np.take(solver.D[(a + 1) % 3], 4, axis=a))
        centre = tuple(n // 2 for n in plane.shape)
        for b in range(2):
            off = list(centre)
            off[b] += 2
            assert 0 < plane[tuple(off)] < plane[centre]


@pytest.mark.parametrize(
    "source",
    [
        CurrentSheet("z", "x", 4e-3, lambda t: 1.0),
        CurrentSheet("z", "x", 4e-3, lambda t: 1.0, width=3e-3),
        CurrentSheet("z", "y", 0.0, lambda t: 1.0),
        ElectricDipole("z", (4e-3, 0.0), lambda t: 1.0),
    ],
)
def test_sources_do_not_drive_the_conducting_wall(source):
    solver = EMFDTDSolver(shape=(9, 8, 1), resolution=1e-3)
    solver.add_source(source)
    solver.run(steps=3)
    assert np.abs(solver.E[2][0]).max() == 0
    assert np.abs(solver.E[2][:, 0]).max() == 0


def test_solvers_sharing_a_boundary_and_a_source_stay_independent():
    layer = EMPML(depth=5)
    sheet = CurrentSheet("z", "x", 30e-3, GaussianPulse(F0))

    def build(dx):
        solver = EMFDTDSolver(shape=(64, 1, 1), resolution=dx)
        solver.add_boundary(layer)
        solver.add_source(sheet)
        return solver

    first = build(1e-3)
    second = build(2e-3)
    first.run(steps=200)
    alone = EMFDTDSolver(shape=(64, 1, 1), resolution=1e-3)
    alone.add_boundary(EMPML(depth=5))
    alone.add_source(CurrentSheet("z", "x", 30e-3, GaussianPulse(F0)))
    alone.run(steps=200)
    np.testing.assert_array_equal(first.E, alone.E)
    assert second._boundaries[0] is not first._boundaries[0]
    assert all(not psi.any() for psi in second._boundaries[0]._layers[0]["e"]["psi"])


def test_measurement_in_a_glass_background():
    """Identical probes measured against themselves: no reflection, unit transmission."""
    glass = Dielectric("glass", eps_r=4.0)
    dx = C_0 / F0 / 40
    solver = EMFDTDSolver(shape=(600, 1, 1), resolution=dx, background=glass)
    solver.add_boundary(EMPML())
    solver.add_source(CurrentSheet("z", "x", 20 * dx, GaussianPulse(F0, bandwidth=F0)))
    probes = [solver.add_probe(name, (i * dx,)) for name, i in (("a", 100), ("b", 300))]
    solver.run(duration=4e-9)
    index = np.full(len(probes[0].t) // 2, 2.0)
    freqs, r, t = measure_slab(
        solver, *probes, *probes, front=200 * dx, thickness=None, index=index
    )
    band = in_band(freqs)
    np.testing.assert_allclose(r[band], 0, atol=1e-12)
    np.testing.assert_allclose(t[band], 1, atol=1e-9)


def test_snapshots_and_reset():
    solver = pulse_grid(courant=0.5)
    solver.enable_snapshots(5)
    solver.run(steps=12)
    snapshots = solver.get_snapshots()
    assert [round(t / solver.dt) for t, _ in snapshots] == [5, 10]
    assert all(np.isfinite(E).all() for _, E in snapshots)
    probe = solver.add_probe("probe", (10 * solver.dx,))
    solver.run(steps=3)
    assert len(probe) == 3
    solver.reset()
    assert solver.time == 0 and solver.step_count == 0
    assert np.abs(solver.E).max() == 0 and np.abs(solver.H).max() == 0
    assert len(probe) == 0 and solver.get_snapshots() == []


def test_spectrum_helper():
    t = np.arange(0, 1e-8, 1e-11)
    freqs, X = spectrum(np.sin(2 * np.pi * 1e9 * t), 1e-11)
    assert freqs[np.argmax(np.abs(X))] == pytest.approx(1e9, abs=2e6)
