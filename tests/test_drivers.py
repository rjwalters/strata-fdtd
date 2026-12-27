"""Coupled driver, far-field surface and CPML, checked against textbook results."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from strata_fdtd import (
    PML,
    DriverParameters,
    FDTDSolver,
    GaussianPulse,
    gaussian_voltage,
    has_native_kernels,
)

RHO, C = 1.2, 343.0
WOOFER = DriverParameters.from_thiele_small(fs=40, Qes=0.4, Qms=5, Vas=0.025, Sd=0.0133, Re=6.0)


def db(x):
    return 20 * np.log10(np.abs(x))


def spectrum(samples, dt, freqs):
    """DFT of a recording at ``freqs``, numbered like ``FarFieldSurface.pressure``."""
    t = (np.arange(len(samples)) + 1) * dt
    return np.array([np.sum(samples * np.exp(-2j * np.pi * f * t)) for f in freqs]) * dt


def two_boxes(side=0.2, dx=0.01, **kwargs):
    """Woofer in the wall between two equal sealed boxes, so nothing is radiated."""
    a = round(side / dx)
    shape = (a + 2, 2 * a + 4, a + 2)
    solver = FDTDSolver(shape=shape, resolution=dx, **kwargs)
    air = np.zeros(shape, bool)
    air[1:-1, 1:a + 1, 1:-1] = air[1:-1, a + 3:-1, 1:-1] = True
    solver.set_geometry(air)
    center = (shape[0] * dx / 2, (a + 2) * dx, shape[2] * dx / 2)
    return solver, center, (a * dx) ** 3


class TestParameters:
    def test_thiele_small_round_trip(self):
        q = WOOFER
        Mms = q.Mmd + DriverParameters.baffle_air_load(q.Sd)
        ws = 1 / np.sqrt(Mms * q.Cms)
        assert ws / (2 * np.pi) == pytest.approx(40)
        assert ws * Mms * q.Re / q.BL**2 == pytest.approx(0.4)
        assert ws * Mms / q.Rms == pytest.approx(5)
        assert RHO * C**2 * q.Sd**2 * q.Cms == pytest.approx(0.025)

    def test_rejects_bad_values(self):
        with pytest.raises(ValueError, match="Mmd"):
            DriverParameters(Sd=0.01, Mmd=0, Cms=1e-3, Rms=1, BL=5, Re=6)
        with pytest.raises(ValueError, match="check the units"):
            DriverParameters.from_thiele_small(fs=40, Qes=0.4, Qms=5, Vas=25, Sd=0.0133, Re=6)


class TestCoupledDriver:
    def test_sealed_box_resonance_and_impedance(self):
        """The air springs of the boxes raise the resonance by the textbook amount."""
        solver, center, volume = two_boxes()
        driver = solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
        solver.run(duration=0.3)
        f = np.arange(80, 150, 0.5)
        z = driver.impedance(f)
        q = WOOFER
        stiffness = 1 / q.Cms + 2 * RHO * C**2 * q.Sd**2 / volume
        # The air load lies between none and the value for an infinite baffle.
        high = np.sqrt(stiffness / q.Mmd) / (2 * np.pi)
        low = np.sqrt(stiffness / (q.Mmd + q.baffle_air_load(q.Sd))) / (2 * np.pi)
        assert low < f[np.abs(z).argmax()] < high
        assert np.abs(z).max() == pytest.approx(q.Re + q.BL**2 / q.Rms, rel=0.01)

    def test_energy_balance(self):
        """Electrical input equals heat, suspension loss and what is stored."""
        solver, center, _ = two_boxes()
        start = 0.5
        driver = solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(300, start))
        solver.run(duration=0.02)
        r, q, dt = driver.record(), WOOFER, solver.dt
        supplied = np.sum(r["voltage"] * r["current"]) * dt
        lost = np.sum(q.Re * r["current"] ** 2 + q.Rms * r["velocity"] ** 2) * dt
        to_air = -np.sum(r["air_force"] * r["velocity"]) * dt
        cone = q.Mmd * r["velocity"][-1] ** 2 / 2 + r["displacement"][-1] ** 2 / (2 * q.Cms)
        assert supplied == pytest.approx(lost + to_air + cone, rel=0.005)
        # Independent of the driver's own force: energy found in the air.
        assert solver.compute_energy() == pytest.approx(to_air, rel=0.05)

    def test_facing_flips_the_cone(self):
        out = []
        for facing in (1, -1):
            solver, center, _ = two_boxes()
            driver = solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800), facing=facing)
            solver.add_probe("p", position=(11, 30, 11))
            solver.run(steps=150)
            out.append((driver.record()["velocity"], solver.get_probe_data("p")["p"]))
        np.testing.assert_allclose(out[0][0], out[1][0], rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(out[0][1], -out[1][1], rtol=1e-3, atol=1e-4)

    @pytest.mark.skipif(not has_native_kernels(), reason="needs native kernels")
    def test_backends_agree(self):
        out = []
        for backend in ("native", "python"):
            solver, center, _ = two_boxes(backend=backend)
            driver = solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
            solver.run(steps=200)
            out.append(driver.record()["velocity"])
        np.testing.assert_allclose(out[0], out[1], atol=1e-5 * np.abs(out[0]).max())

    def test_reset_repeats(self):
        solver, center, _ = two_boxes()
        driver = solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
        solver.run(steps=60)
        first = driver.record()["velocity"]
        solver.reset()
        solver.run(steps=60)
        np.testing.assert_array_equal(first, driver.record()["velocity"])

    def test_misuse_is_refused(self):
        solver, center, _ = two_boxes()
        solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
        with pytest.raises(ValueError, match="already exists"):
            solver.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
        with pytest.raises(RuntimeError, match="before adding"):
            solver.set_geometry(np.ones(solver.shape, bool))
        coarse, center, _ = two_boxes(dx=0.05)
        with pytest.raises(ValueError, match="finer grid"):
            coarse.add_driver("w", WOOFER, center, "y", gaussian_voltage(800))
        with pytest.raises(ValueError, match="no air on one side"):
            solver.add_driver("x", WOOFER, (0.11, 0.005, 0.11), "y", gaussian_voltage(800))


class TestRadiation:
    def test_piston_in_baffle_matches_rayleigh(self):
        """Levels on and off axis up to ka = 2.7 against the Rayleigh integral."""
        dx, a, r0 = 0.0075, 0.05, 0.2
        # Critically damped, so the cone is at rest well before the run ends and
        # cutting the record short does not disturb the spectra.
        q = DriverParameters(Sd=np.pi * a**2, Mmd=0.05, Cms=1e-6, Rms=450, BL=5, Re=6)
        shape, wall = (80, 50, 80), 14
        solver = FDTDSolver(shape=shape, resolution=dx)
        air = np.ones(shape, bool)
        air[:, wall:wall + 2] = False
        solver.set_geometry(air)
        solver.add_boundary(PML(depth=10))
        c, y0 = shape[0] * dx / 2, (wall + 2) * dx
        driver = solver.add_driver("p", q, (c, (wall + 1) * dx, c), "y", gaussian_voltage(4000))
        spots = {}
        for angle in (0, 30, 60):
            t = np.radians(angle)
            index = tuple(int(v / dx) for v in (c + r0 * np.sin(t), y0 + r0 * np.cos(t), c))
            solver.add_probe(str(angle), position=index)
            spots[angle] = (np.array(index) + 0.5) * dx
        solver.run(duration=0.008)

        velocity = np.abs(driver.record()["velocity"])
        assert velocity[-1] < 1e-3 * velocity.max()
        f = np.array([500.0, 1000, 2000, 3000])
        v = driver.spectrum("velocity", f)
        r, phi = np.meshgrid((np.arange(40) + 0.5) / 40 * a, (np.arange(60) + 0.5) / 60 * 2 * np.pi)
        area = r * (a / 40) * (2 * np.pi / 60)
        t = (np.arange(solver.step_count) + 1) * solver.dt
        for angle, x in spots.items():
            d = np.sqrt((x[0] - c - r * np.cos(phi)) ** 2 + (x[1] - y0) ** 2 + (x[2] - c - r * np.sin(phi)) ** 2)
            data = solver.get_probe_data(str(angle))[str(angle)]
            for fk, vk in zip(f, v, strict=True):
                got = np.sum(data * np.exp(-2j * np.pi * fk * t)) * solver.dt
                want = 1j * fk * RHO * vk * np.sum(np.exp(-2j * np.pi * fk / C * d) / d * area)
                assert abs(db(got / want)) < 0.5, (angle, fk)

    def test_far_field_surface_matches_probes(self):
        """The surface integral equals the simulated pressure, with a scatterer inside."""
        solver = FDTDSolver(shape=(70, 60, 64), resolution=0.01)
        air = np.ones(solver.shape, bool)
        air[28:40, 24:36, 26:38] = False
        solver.set_geometry(air)
        solver.add_boundary(PML(depth=10))
        solver.add_source(GaussianPulse(position=(25, 30, 32), frequency=1200))
        f = np.array([300.0, 600, 1000, 1500, 2000])
        surface = solver.add_far_field_surface(18, f)
        spots = [(13, 30, 32), (56, 40, 20), (34, 13, 45)]
        for n, s in enumerate(spots):
            solver.add_probe(str(n), position=s)
        solver.run(duration=0.012)
        got = surface.pressure((np.array(spots) + 0.5) * 0.01)
        for n in range(3):
            want = spectrum(solver.get_probe_data(str(n))[str(n)], solver.dt, f)
            assert np.all(np.abs(got[:, n] / want - 1) < 0.05), n
        with pytest.raises(ValueError, match="outside"):
            surface.pressure((0.35, 0.3, 0.32))

    def test_piston_on_finite_baffle_far_field_matches_probes(self):
        """A box round a piston on a finite baffle reproduces probes on axis, off axis and behind.

        The Rayleigh integral is no reference for a finite baffle: its edges move the level
        by several dB. The pressure the simulation itself records at 0.15 m is, in front and
        behind the baffle.
        """
        dx, a, r0 = 0.0075, 0.05, 0.15
        q = DriverParameters(Sd=np.pi * a**2, Mmd=0.05, Cms=1e-6, Rms=450, BL=5, Re=6)
        pml, side, margin = 10, 28, 21  # 0.21 m baffle; the box passes 2 cells outside its edge
        n = 2 * (margin + 16)  # the 60 deg probe lies 2 cells outside the box
        y_wall = 26  # leaves room for the probe behind the baffle and the PML
        shape = (n, y_wall + 33, n)
        solver = FDTDSolver(shape=shape, resolution=dx)
        air = np.ones(shape, bool)
        c = n // 2
        baffle = slice(c - side // 2, c + side // 2)
        air[baffle, y_wall : y_wall + 2, baffle] = False
        solver.set_geometry(air)
        solver.add_boundary(PML(depth=pml))
        driver = solver.add_driver(
            "p", q, (c * dx, (y_wall + 1) * dx, c * dx), "y", gaussian_voltage(4000)
        )
        f = np.array([500.0, 1000, 2000, 3000])
        surface = solver.add_far_field_surface(margin, f)
        spots = {}
        for angle in (0, 30, 60, 150):
            t = np.radians(angle)
            index = (
                c + int(round(r0 / dx * np.sin(t))),
                y_wall + 2 + int(round(r0 / dx * np.cos(t))),
                c,
            )
            solver.add_probe(str(angle), position=index)
            spots[angle] = (np.array(index) + 0.5) * dx
        solver.run(duration=0.008)

        velocity = np.abs(driver.record()["velocity"])
        assert velocity[-1] < 1e-3 * velocity.max()

        got = surface.pressure(np.array(list(spots.values())))
        for m, angle in enumerate(spots):
            data = solver.get_probe_data(str(angle))[str(angle)]
            want = spectrum(data, solver.dt, f)
            assert np.all(np.abs(got[:, m] / want - 1) < 0.05), angle
        with pytest.raises(ValueError, match="outside"):
            surface.pressure((c * dx, (y_wall + 4) * dx, c * dx))


class TestPortedBox:
    def test_port_tuning(self):
        """The impedance dip sits at the Helmholtz frequency of box and port."""
        path = Path(__file__).resolve().parents[1] / "examples" / "loudspeaker_response.py"
        example = runpy.run_path(str(path))
        _, driver, _, _ = example["simulate"](True, np.array([200.0, 1000.0]), 0.01, 0.2)
        f = np.arange(45.0, 90.0)
        tuning = f[np.abs(driver.impedance(f)).argmin()]
        width, height, length = example["PORT"]
        area = width * height
        tube_inside = (width + 0.02) * (height + 0.01) * (length - example["WALL"])  # floor is shared
        volume = np.prod(example["INNER"]) - tube_inside
        radius = np.sqrt(area / np.pi)
        # End correction: 0.6 to 0.85 radii at each end, depending on its surroundings.
        low, high = (
            C / (2 * np.pi) * np.sqrt(area / (volume * (length + 2 * k * radius))) for k in (0.85, 0.6)
        )
        assert low - 1.5 < tuning < high + 1.5


class TestPML:
    @pytest.mark.parametrize("backend", ["native", "python"])
    def test_echo_below_60_db(self, backend):
        """Against a grid too large for any echo to return in time."""
        if backend == "native" and not has_native_kernels():
            pytest.skip("needs native kernels")
        pulse, offsets = 2000, [      # 10 cells per wavelength up to 3.4 kHz
            (6, 0, 0), (6, 6, 0), (6, 6, 6),
        ]

        def run(n, depth):
            solver = FDTDSolver(shape=(n,) * 3, resolution=0.01, backend=backend)
            if depth:
                solver.add_boundary(PML(depth=depth))
            m = n // 2
            solver.add_source(GaussianPulse(position=(m,) * 3, frequency=pulse))
            for k, o in enumerate(offsets):
                solver.add_probe(str(k), position=tuple(m + v for v in o))
            solver.run(duration=0.0024)
            return np.array([solver.get_probe_data(str(k))[str(k)] for k in range(3)])

        free, layer = run(100, 0), run(56, 10)
        echo = np.abs(layer - free).max(axis=1) / np.abs(free).max(axis=1)
        assert np.all(db(echo) < -60), db(echo)
