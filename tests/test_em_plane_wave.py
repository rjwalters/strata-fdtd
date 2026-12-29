"""The total-field/scattered-field plane wave.

In an empty grid nothing may leave the box; with a dielectric cylinder in it,
the scattered field outside is compared with the analytic series.
"""

import numpy as np
import pytest

from strata_fdtd.core.solver import has_native_kernels
from strata_fdtd.em import (
    C_0,
    EMPML,
    VACUUM,
    WATER,
    Dielectric,
    EMFDTDSolver,
    GaussianPulse,
    PlaneWave,
    cylinder_scattering,
)

F0 = 10e9
WAVELENGTH = C_0 / F0
DX = WAVELENGTH / 20
PULSE = GaussianPulse(F0, bandwidth=F0)

SHAPE_1D = (80, 1, 1)
BOX_1D = ((20, 60),)
SHAPE_2D = (50, 44, 1)
BOX_2D = ((12, 36), (10, 30))
SHAPE_3D = (26, 28, 30)
BOX_3D = ((8, 17), (8, 19), (9, 22))


def metres(box, dx=DX):
    return tuple((low * dx, high * dx) for low, high in box)


def wave(component="z", direction="+x", box=BOX_1D, waveform=PULSE):
    return PlaneWave(component, direction, metres(box), waveform)


def grid(shape=SHAPE_1D, pml=6, **kwargs):
    solver = EMFDTDSolver(shape=shape, resolution=DX, **kwargs)
    if pml:
        solver.add_boundary(EMPML(depth=pml))
    return solver


def interior(box):
    """Cells well away from the surface, inside it."""
    inner = [slice(None)] * 3
    for axis, (low, high) in enumerate(box):
        inner[axis] = slice(low + 1, high)
    return tuple(inner)


def exterior(shape, box, electric):
    """Every E (or H) sample outside the box, shaped like the field.

    Component c of E sits half a cell beyond its index along axis c, and of H
    along the two other axes. The faces themselves belong to the box.
    """
    outer = np.zeros((3, *shape), bool)
    index = np.indices(shape)
    for c in range(3):
        for axis, (low, high) in enumerate(box):
            at = index[axis] + (0.5 if (axis == c) == electric else 0.0)
            outer[c] |= (at < low) | (at > high)
    return outer


# =============================================================================
# Empty grid
# =============================================================================


@pytest.mark.parametrize(
    "shape,box,component,direction,background",
    [
        (SHAPE_1D, BOX_1D, "z", "+x", VACUUM),
        (SHAPE_1D, BOX_1D, "y", "-x", VACUUM),
        (SHAPE_1D, BOX_1D, "z", "+x", WATER),
        (SHAPE_2D, BOX_2D, "z", "+x", VACUUM),  # TMz
        (SHAPE_2D, BOX_2D, "z", "-y", VACUUM),
        (SHAPE_2D, BOX_2D, "y", "+x", VACUUM),  # TEz
        (SHAPE_2D, BOX_2D, "x", "+y", VACUUM),
        (SHAPE_2D, BOX_2D, "y", "-x", Dielectric("lossy", eps_r=2.0, mu_r=3.0, sigma=1.0)),
        (SHAPE_3D, BOX_3D, "y", "+x", VACUUM),
        (SHAPE_3D, BOX_3D, "z", "-x", VACUUM),
        (SHAPE_3D, BOX_3D, "z", "+y", VACUUM),
        (SHAPE_3D, BOX_3D, "x", "-y", VACUUM),
        (SHAPE_3D, BOX_3D, "x", "+z", VACUUM),
        (SHAPE_3D, BOX_3D, "y", "-z", VACUUM),
    ],
)
def test_nothing_leaves_the_box_of_an_empty_grid(shape, box, component, direction, background):
    solver = grid(shape, background=background)
    solver.add_source(wave(component, direction, box))
    inner = interior(box)
    outer_e, outer_h = (exterior(shape, box, electric) for electric in (True, False))
    peak = leak_e = leak_h = 0.0
    for _ in range(250):
        solver.step()
        # np.maximum, unlike max, keeps a NaN, so a blown-up field fails below.
        peak = np.maximum(peak, np.abs(solver.E[(slice(None), *inner)]).max())
        leak_e = np.maximum(leak_e, np.abs(solver.E[outer_e]).max())
        leak_h = np.maximum(leak_h, np.abs(solver.H[outer_h]).max() * background.impedance)
    assert np.isfinite(peak) and peak > 0.1  # the wave was in the box
    assert leak_e < 1e-5 * peak  # 100 dB
    assert leak_h < 1e-5 * peak


@pytest.mark.parametrize(
    "component,direction",
    [(c, sign + a) for a in "xyz" for sign in "+-" for c in "xyz" if c != a],
)
def test_wave_travels_the_requested_way_with_the_requested_polarisation(component, direction):
    axis = "xyz".index(direction[1])
    solver = grid(SHAPE_3D)
    solver.add_source(wave(component, direction, BOX_3D))
    probe = solver.add_probe("centre", (12.5 * DX, 13.5 * DX, 15.5 * DX))
    solver.run(steps=150)
    E, H = probe.E[:-1], probe.H_at_t
    c = "xyz".index(component)
    assert np.abs(E[:, c]).max() == pytest.approx(0.8, abs=0.15)
    assert np.abs(np.delete(E, c, axis=1)).max() < 1e-12
    poynting = np.cross(E, H).sum(axis=0)
    assert poynting[axis] * (1 if direction[0] == "+" else -1) > 0
    assert np.abs(np.delete(poynting, axis)).max() < 1e-12 * np.abs(poynting[axis])


@pytest.mark.parametrize("direction,face", [("+x", 20), ("-x", 60)])
@pytest.mark.parametrize("pml", [0, 6], ids=["walls", "pml"])
@pytest.mark.parametrize("backend", ["python", "native"])
def test_waveform_is_the_field_one_cell_upstream_of_the_entry_face(direction, face, pml, backend):
    """At courant = 1 the 1D scheme is exact: one cell takes one step."""
    if backend == "native" and not has_native_kernels():
        pytest.skip("Native kernels not available")
    solver = grid(pml=pml, courant=1.0, backend=backend)
    solver.add_source(wave(direction=direction))
    probe = solver.add_probe("face", (face * DX,))
    solver.run(steps=60)
    np.testing.assert_allclose(probe.E[:, 2], PULSE(probe.t - solver.dt), atol=1e-12)


def test_incident_grid_does_not_reflect():
    solver = grid()
    solver.add_source(wave())
    solver.run(steps=1000)
    assert np.abs(solver.E).max() < 1e-4


# =============================================================================
# Refusals
# =============================================================================


@pytest.mark.parametrize(
    "shape,kwargs,match",
    [
        (SHAPE_2D, {"direction": "x"}, "direction"),
        (SHAPE_2D, {"direction": "+xy"}, "direction"),
        (SHAPE_2D, {"component": "x", "direction": "+z"}, "one cell wide"),
        (SHAPE_2D, {"component": "x"}, "transverse"),
        (SHAPE_2D, {"component": "w"}, "component"),
        (SHAPE_2D, {"box": BOX_1D}, "pair"),
        (SHAPE_2D, {"box": BOX_3D}, "pair"),
        (SHAPE_2D, {"box": ((0, 36), (10, 30))}, "1 <= low"),
        (SHAPE_2D, {"box": ((12, 50), (10, 30))}, "1 <= low"),
        (SHAPE_2D, {"box": ((12, 12), (10, 30))}, "1 <= low"),
    ],
)
def test_unsupported_waves_are_refused(shape, kwargs, match):
    solver = grid(shape, pml=0)
    with pytest.raises(ValueError, match=match):
        solver.add_source(wave(**{"box": BOX_2D, **kwargs}))
    assert not solver._waves


@pytest.mark.parametrize("box", [((6, 36), (10, 30)), ((12, 44), (10, 30)), ((12, 36), (10, 38))])
def test_box_touching_the_absorbing_layer_is_refused_in_either_order(box):
    solver = grid(SHAPE_2D, pml=6)
    with pytest.raises(ValueError, match="absorbing layer"):
        solver.add_source(wave(box=box))
    assert not solver._waves

    solver = grid(SHAPE_2D, pml=0)
    solver.add_source(wave(box=box))
    with pytest.raises(ValueError, match="absorbing layer"):
        solver.add_boundary(EMPML(depth=6))
    assert not solver._boundaries


def test_box_one_cell_clear_of_the_layer_is_accepted():
    box = ((7, 43), (7, 37))
    solver = grid(SHAPE_2D, pml=6)
    solver.add_source(wave(box=box))
    outer = exterior(SHAPE_2D, box, True)
    solver.run(steps=100)
    assert np.abs(solver.E[2, 7:43, 7:37]).max() > 0.2
    assert np.abs(solver.E[outer]).max() < 1e-5


@pytest.mark.parametrize("cell", [(12, 20), (36, 20), (20, 10), (20, 30), (3, 3), (40, 20)])
def test_media_on_or_outside_the_box_are_refused_in_either_order(cell):
    glass = Dielectric("glass", eps_r=4.0)
    mask = np.zeros(SHAPE_2D, bool)
    mask[cell] = True

    solver = grid(SHAPE_2D, pml=0)
    solver.add_source(wave(box=BOX_2D))
    eps, dt = solver.eps.copy(), solver.dt
    with pytest.raises(ValueError, match="strictly inside"):
        solver.set_material(glass, mask)
    np.testing.assert_array_equal(solver.eps, eps)
    assert solver.dt == dt and not solver._material_id.any()

    solver = grid(SHAPE_2D, pml=0)
    solver.set_material(glass, mask)
    with pytest.raises(ValueError, match="strictly inside"):
        solver.add_source(wave(box=BOX_2D))
    assert not solver._waves


def test_media_inside_the_box_and_background_anywhere_are_accepted():
    solver = grid(SHAPE_2D, pml=0)
    solver.add_source(wave(box=BOX_2D))
    mask = np.zeros(SHAPE_2D, bool)
    mask[13:36, 11:30] = True
    solver.set_material(Dielectric("glass", eps_r=4.0), mask)
    solver.set_material(Dielectric("also vacuum"), ~mask)


# =============================================================================
# Reset, timestep changes and sharing
# =============================================================================


def record(solver, steps=200):
    probe = solver.add_probe("p", (30 * DX,))
    solver.run(steps=steps)
    return probe.E.copy(), probe.H.copy()


def test_reset_and_rerun_give_the_same_result():
    solver = grid()
    solver.add_source(wave())
    first = record(solver)
    solver.reset()
    second = record(solver)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


@pytest.mark.parametrize("run_first", [False, True])
def test_timestep_lowered_after_add_source_reaches_the_incident_grid(run_first):
    fast = Dielectric("fast", eps_r=0.5)
    mask = np.zeros(SHAPE_1D, bool)
    mask[30:40] = True

    expected = grid(pml=0)
    expected.set_material(fast, mask)
    expected.add_source(wave())

    solver = grid(pml=0)
    solver.add_source(wave())
    if run_first:
        solver.run(steps=20)
        solver.reset()
    solver.set_material(fast, mask)

    assert solver.dt == expected.dt < grid(pml=0).dt
    np.testing.assert_array_equal(record(solver)[0], record(expected)[0])


def test_solvers_sharing_a_plane_wave_stay_independent():
    source = wave()
    first, second = grid(), grid(courant=0.5)
    for solver in (first, second):
        solver.add_source(source)
    alone = grid()
    alone.add_source(wave())
    probes = [s.add_probe("p", (30 * DX,)) for s in (first, second, alone)]
    for _ in range(150):
        for solver in (first, second, alone):
            solver.step()
    np.testing.assert_array_equal(probes[0].E, probes[2].E)


# =============================================================================
# Scattering from a dielectric cylinder
# =============================================================================


def test_cylinder_series_satisfies_the_boundary_conditions():
    k, a, index = 200.0, 10e-3, 2.0
    theta = np.linspace(0, np.pi, 7)
    h = 1e-7
    for polarization, jump in (("TM", 1.0), ("TE", index**2)):
        np.testing.assert_allclose(
            cylinder_scattering(k, a, 1.0, 1.5 * a, theta, polarization), 0, atol=1e-12
        )

        def total(r, polarization=polarization):
            incident = np.exp(-1j * k * r * np.cos(theta))
            return cylinder_scattering(k, a, index, r, theta, polarization) + incident

        np.testing.assert_allclose(total(a - 1e-12), total(a + 1e-12), atol=1e-8)
        inside = (total(a - h) - total(a - 2 * h)) / h
        outside = (total(a + 2 * h) - total(a + h)) / h
        np.testing.assert_allclose(inside, jump * outside, atol=1e-2 * np.abs(inside).max())


@pytest.mark.parametrize(
    "polarization,index,expected",
    [
        ("TM", 10.0, 0.13451542 + 0.76375808j),
        ("TE", 10.0, -0.06618786 + 0.78158882j),
        ("TM", 30 - 29j, 0.1371310333 + 1.0007063422j),
        ("TE", 30 - 29j, -0.1614897739 + 1.0503748283j),
    ],
)
def test_cylinder_series_is_finite_for_a_large_dense_cylinder(polarization, index, expected):
    value = cylinder_scattering(30.0, 1.0, index, 1.5, 0.5, polarization)
    assert value == pytest.approx(expected, abs=1e-8)
    # Inside too, and the two sides still meet at the surface.
    theta = np.linspace(0, np.pi, 7)
    deep = cylinder_scattering(30.0, 1.0, index, np.array([[0.0], [0.5], [0.999]]), theta, polarization)
    assert np.isfinite(deep).all()
    inside, outside = (
        cylinder_scattering(30.0, 1.0, index, r, theta, polarization)
        for r in (1 - 1e-12, 1.0)
    )
    np.testing.assert_allclose(inside, outside, atol=1e-8)


@pytest.mark.parametrize(
    "polarization,inside,outside",
    [
        ("TM", -0.3642977171 - 0.8228962732j, 0.5378506153 + 0.9529714417j),
        ("TE", -0.4935606270 - 0.8188675560j, 0.4397071121 + 0.8845701214j),
    ],
)
def test_cylinder_series_is_finite_when_interior_bessel_functions_underflow(
    polarization, inside, outside
):
    # Index below the surroundings: J_n(index k a) underflows at orders that
    # still contribute to the field.
    value = cylinder_scattering(350.0, 1.0, 0.1, np.array([0.999, 1.5]), 0.5, polarization)
    np.testing.assert_allclose(value, [inside, outside], atol=1e-8)


def cylinder_error(polarization, cells_per_wavelength):
    """Relative L2 error of the scattered field around a cylinder of eps_r = 4.

    The metric is ``||fdtd - series|| / ||series||`` over the complex phasors
    of the scattered axial field (E_z for TM, H_z for TE), divided by the
    incident field on the axis, at 12 points on a circle of radius 0.75
    wavelengths and at 0.8, 1 and 1.2 times the centre frequency.
    """
    tm = polarization == "TM"
    dx = WAVELENGTH / cells_per_wavelength
    pml = cells_per_wavelength // 2
    n = 2 * cells_per_wavelength + 2 * pml
    radius = WAVELENGTH / np.pi
    offset = 0.0 if tm else 0.5  # E_z sits on the nodes, H_z at cell centres
    centre = (n // 2 + offset) * dx
    frequencies = F0 * np.array([0.8, 1.0, 1.2])
    half = 0.5 * WAVELENGTH

    def run(cylinder, points):
        solver = EMFDTDSolver(shape=(n, n, 1), resolution=dx)
        solver.add_boundary(EMPML(depth=pml))
        side = (centre - half, centre + half)
        solver.add_source(PlaneWave("z" if tm else "y", "+x", (side, side), PULSE))
        if cylinder:
            # One mask serves every component: sample it at the mean position of
            # the E components in play (the node for E_z; E_x and E_y for TE).
            at = (np.arange(n) + (0.0 if tm else 0.25)) * dx
            distance = np.hypot(*np.meshgrid(at - centre, at - centre, indexing="ij"))
            solver.set_material(Dielectric("glass", eps_r=4.0), (distance < radius)[:, :, None])
        probes = [solver.add_probe(str(i), point) for i, point in enumerate(points)]
        solver.run(duration=14 / F0)
        values = []
        for probe in probes:
            samples = probe.E[:, 2] if tm else probe.H[:, 2]
            times = probe.t if tm else probe.t - solver.dt / 2
            values.append(np.exp(-2j * np.pi * np.outer(frequencies, times)) @ samples)
        return np.array(values)

    angles = 2 * np.pi * np.arange(12) / 12
    ring = centre + 0.75 * WAVELENGTH * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    points = (np.rint(ring / dx - offset) + offset) * dx
    incident = run(False, [(centre, centre)])[0]
    measured = run(True, points) / incident
    x, y = (points - centre).T
    k = 2 * np.pi * frequencies / C_0
    series = np.stack(
        [
            cylinder_scattering(ki, radius, 2.0, np.hypot(x, y), np.arctan2(y, x), polarization)
            for ki in k
        ],
        axis=1,
    )
    return np.linalg.norm(measured - series) / np.linalg.norm(series)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_cylinder_scattering_converges_to_the_series(polarization):
    coarse = cylinder_error(polarization, 16)
    fine = cylinder_error(polarization, 32)
    assert coarse < 0.25
    assert fine < 0.06
    assert fine < coarse
