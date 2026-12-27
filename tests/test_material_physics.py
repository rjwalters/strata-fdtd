"""Materials in the time domain against their exact frequency-domain behaviour."""

import numpy as np
import pytest

from strata_fdtd import PML, FDTDSolver
from strata_fdtd.core.solver import _HAS_NATIVE
from strata_fdtd.core.solver_gpu import BatchedGPUFDTDSolver, GPUFDTDSolver, has_gpu_support
from strata_fdtd.materials import (
    BUTYL_RUBBER,
    FIBERGLASS_48,
    MDF_MEDIUM,
    POLYESTER_BATTING,
    Pole,
    PoleType,
    SimpleMaterial,
)
from strata_fdtd.materials.library import MATERIALS

BACKENDS = [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not _HAS_NATIVE, reason="no native kernels")),
    pytest.param("gpu", marks=pytest.mark.skipif(not has_gpu_support(), reason="no GPU")),
    pytest.param("torch", marks=pytest.mark.skipif(not has_gpu_support(), reason="no GPU")),
]
RHO, C = 1.2, 343.0
FREQS = np.array([300, 500, 1000, 2000, 3000])


class Field:
    """The same few operations on FDTDSolver and GPUFDTDSolver."""

    def __init__(self, backend, shape, dx):
        self.torch = backend == "torch"
        self.solver = (GPUFDTDSolver(shape, dx) if self.torch
                       else FDTDSolver(shape=shape, resolution=dx, backend=backend))

    def material(self, material, mask):
        if self.torch:
            self.solver.add_material(material, mask)
        else:
            self.solver.set_material_region(mask, self.solver.register_material(material))

    def start(self, p):
        if self.torch:
            self.solver._p.copy_(self.solver._p.new_tensor(p))
        else:
            self.solver.p[:] = p

    def pressure(self, cell):
        return float((self.solver._p if self.torch else self.solver.p)[cell])


def reflection(backend, material, cells, dx=4e-3, length=600):
    """Reflection of a layer on a rigid wall, from a plane pulse in a narrow tube.

    Returns the ratio reflected/incident at the front of the layer at FREQS.
    """
    shape = (2, 2, length)
    front = length - cells
    field = Field(backend, shape, dx)
    mask = np.zeros(shape, bool)
    mask[:, :, front:] = True
    field.material(material, mask)
    z = (np.arange(length) + 0.5) * dx
    probe = length // 2
    # Half a pulse against the far wall, so that all of it travels to the layer
    field.start(np.broadcast_to(np.exp(-((z / 0.03) ** 2)), shape).astype(np.float32))
    dt = field.solver.dt
    signal = []
    # Stop before the reflection comes back from the far wall
    for _ in range(int(2.2 * length * dx / C / dt)):
        field.solver.step()
        signal.append(field.pressure((0, 0, probe)))
    signal = np.array(signal)
    t = (np.arange(len(signal)) + 1) * dt
    split = length * dx / C
    phase = np.exp(-2j * np.pi * np.outer(FREQS, t))
    incident = phase @ (signal * (t < split))
    reflected = phase @ (signal * (t >= split))
    # numerical wavenumber of the grid along an axis
    w = 2 * np.pi * FREQS
    k = 2 / dx * np.arcsin(dx / (C * dt) * np.sin(w * dt / 2))
    return reflected / incident * np.exp(2j * k * (front * dx - z[probe]))


def exact_reflection(rho, K, thickness):
    w = 2 * np.pi * FREQS
    Z = -1j * np.sqrt(rho * K) / np.tan(w * np.sqrt(rho / K) * thickness)
    return (Z - RHO * C) / (Z + RHO * C)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("material", [FIBERGLASS_48, POLYESTER_BATTING], ids=lambda m: m.name)
def test_porous_layer_absorbs_like_the_jca_model(backend, material):
    """A 48 mm layer in an impedance tube, compared with the exact JCA formula."""
    R = reflection(backend, material, cells=12)
    w = 2 * np.pi * FREQS
    exact = exact_reflection(material.jca_density(w), material.jca_modulus(w), 0.048)
    np.testing.assert_allclose(1 - abs(R) ** 2, 1 - abs(exact) ** 2, atol=0.01)
    np.testing.assert_allclose(R, exact, atol=0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonant_material(backend):
    """Lorentz poles in density and modulus, against their own effective properties."""
    material = SimpleMaterial("resonant", _rho=1.5, _c=300.0, _poles=[
        Pole(PoleType.LORENTZ, 0.5, "density", omega_0=2 * np.pi * 1500, gamma=4000),
        Pole(PoleType.LORENTZ, -0.4, "modulus", omega_0=2 * np.pi * 800, gamma=3000),
    ])
    R = reflection(backend, material, cells=12)
    w = 2 * np.pi * FREQS
    exact = exact_reflection(material.effective_density(w), material.effective_modulus(w), 0.048)
    np.testing.assert_allclose(R, exact, atol=0.015)


def test_plain_fluid_uses_its_own_density_and_stiffness():
    """A layer without poles, five times as dense as air."""
    material = SimpleMaterial("dense gas", _rho=6.0, _c=150.0)
    R = reflection("auto", material, cells=24, dx=2e-3, length=1200)
    exact = exact_reflection(6.0 + 0j, 6.0 * 150.0**2, 0.048)
    np.testing.assert_allclose(R, exact, atol=0.02)


@pytest.mark.parametrize("backend", BACKENDS)
def test_material_never_adds_energy(backend):
    """A closed, partly filled box rings down and stays down."""
    rng = np.random.default_rng(1)
    shape = (16, 14, 12)
    mask = rng.random(shape) < 0.5  # as many interfaces as possible
    field = Field(backend, shape, 5e-3)
    field.material(FIBERGLASS_48, mask)
    p = rng.standard_normal(shape).astype(np.float32)
    field.start(p - p.mean())
    for _ in range(3000 if backend in ("python", "native") else 800):
        field.solver.step()
    assert max(abs(field.pressure(c)) for c in np.ndindex(shape[:2] + (2,))) < 0.02


@pytest.mark.skipif(not _HAS_NATIVE, reason="no native kernels")
def test_backends_agree_on_a_stretched_grid():
    from strata_fdtd import NonuniformGrid

    results = []
    for backend in ("python", "native"):
        grid = NonuniformGrid.from_stretch(
            shape=(18, 14, 16), base_resolution=3e-3, stretch_x=1.04, stretch_z=1.03)
        solver = FDTDSolver(grid=grid, backend=backend)
        solver.set_material_box(solver.register_material(FIBERGLASS_48), (8, 18), (0, 9), (3, 16))
        solver.p[4, 7, 5] = 1
        for _ in range(200):
            solver.step()
        results.append(solver.p.copy())
    np.testing.assert_allclose(*results, atol=1e-5)
    assert np.abs(results[0]).max() > 1e-3


@pytest.mark.skipif(not has_gpu_support(), reason="no GPU")
def test_batched_solver_matches_single():
    shape = (20, 16, 16)
    mask = np.zeros(shape, bool)
    mask[10:] = True
    single = GPUFDTDSolver(shape, 4e-3)
    batched = BatchedGPUFDTDSolver(shape, 4e-3, bands=[(500, 200), (1000, 400)])
    p = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    for solver in (single, batched):
        solver.add_material(FIBERGLASS_48, mask)
        solver._p[...] = solver._p.new_tensor(p)
    batched._evaluate_sources = lambda t: np.zeros(2, np.float32)
    for _ in range(50):
        single.step()
        batched.step()
    for band in range(2):
        np.testing.assert_allclose(
            batched._p[band].cpu().numpy(), single._p.cpu().numpy(), atol=1e-4)


def test_stiff_material_lowers_the_timestep():
    solver = FDTDSolver(shape=(10, 10, 10), resolution=5e-3)
    before = solver.dt
    mask = np.zeros(solver.shape, bool)
    mask[4:7, 4:7, 4:7] = True
    with pytest.warns(UserWarning, match="Timestep reduced"):
        solver.set_material_region(mask, solver.register_material(MDF_MEDIUM))
    assert solver.dt < before / 3
    solver.p[1, 1, 1] = 1
    for _ in range(2000):
        solver.step()
    assert np.abs(solver.p).max() < 1


def test_absorber_keeps_the_timestep():
    solver = FDTDSolver(shape=(10, 10, 10), resolution=5e-3)
    before = solver.dt
    solver.set_material_box(solver.register_material(FIBERGLASS_48), (5, 10), (0, 10), (0, 10))
    assert solver.dt == before


@pytest.mark.parametrize("chi,target", [(-0.5, "density"), (0.5, "modulus"), (-1.5, "modulus")])
def test_amplifying_materials_are_refused(chi, target):
    material = SimpleMaterial("bad", _poles=[Pole(PoleType.DEBYE, chi, target, tau=1e-4)])
    with pytest.raises(ValueError, match="bad"):
        FDTDSolver(shape=(5, 5, 5), resolution=1e-3).register_material(material)


POROUS = [m for c in ("fiberglass", "mineral_wool", "foam", "fibrous") for m in MATERIALS[c].values()]


@pytest.mark.parametrize("material", POROUS, ids=lambda m: m.name)
def test_pole_fit_follows_jca(material):
    """Library absorbers match the exact model from 50 Hz to 10 kHz."""
    result = material.validate_pole_fit(2 * np.pi * np.geomspace(50, 10e3, 100))
    assert result["density_max_error"] < 0.05
    assert result["modulus_max_error"] < 0.02


@pytest.mark.parametrize("material", [MDF_MEDIUM, BUTYL_RUBBER], ids=lambda m: m.name)
def test_solid_has_its_loss_factor(material):
    eta = material.loss_factor_spectrum(2 * np.pi * material.ref_frequency)
    assert eta == pytest.approx(material.loss_factor, rel=0.01)


SOLVER_BACKENDS = BACKENDS[:3]  # the ones with a convolutional PML


@pytest.mark.parametrize("backend", SOLVER_BACKENDS)
@pytest.mark.parametrize(
    "material",
    [
        FIBERGLASS_48,
        POLYESTER_BATTING,
        SimpleMaterial(name="slow", _rho=6.0, _c=150.0),
        SimpleMaterial(name="light", _rho=0.3, _c=343.0),
    ],
    ids=lambda m: m.name,
)
def test_material_running_through_the_pml_stays_stable(backend, material):
    n = 28
    solver = FDTDSolver(shape=(n, n, n), resolution=5e-3, backend=backend)
    mask = np.zeros(solver.shape, bool)
    mask[:, :, :10] = True
    solver.set_material_region(mask, solver.register_material(material))
    solver.add_boundary(PML(depth=8))
    r2 = sum((np.arange(n) - n // 2).reshape(s) ** 2 for s in ((-1, 1, 1), (1, -1, 1), (1, 1, -1)))
    solver.p[:] = np.exp(-r2 / 8)
    solver.run(steps=1200)
    assert np.abs(solver.p).max() < 1e-3


def test_material_in_the_pml_absorbs():
    """A slab that fills a tube to its end sends back little more than its front face does."""

    def echo(length, pml):
        solver = FDTDSolver(shape=(3, 3, length), resolution=5e-3)
        mask = np.zeros(solver.shape, bool)
        mask[:, :, 150:] = True
        solver.set_material_region(
            mask, solver.register_material(SimpleMaterial(name="x", _rho=2.4, _c=300.0)))
        if pml:
            solver.add_boundary(PML(depth=20, axis="z"))
        z = np.arange(length)
        solver.p[:] = np.exp(-((z - 90) / 8.0) ** 2)
        trace = []
        for _ in range(420):
            solver.step()
            trace.append(solver.p[1, 1, 120])
        return np.array(trace)

    long, short = echo(700, False), echo(210, True)
    # The left-going half meets the PML only in `short`, so compare before it returns.
    window = slice(0, 330)
    assert np.abs(short - long)[window].max() < 0.02 * np.abs(long).max()


@pytest.mark.parametrize("backend", BACKENDS)
def test_geometry_change_after_stepping_updates_materials(backend):
    def run(reuse):
        field = Field(backend, (20, 20, 20), 5e-3)
        slab = np.zeros((20, 20, 20), bool)
        slab[:, :, :8] = True
        opened = np.ones((20, 20, 20), bool)
        if reuse:
            field.solver.set_geometry(~slab | (np.arange(20)[:, None, None] < 10))
        field.material(FIBERGLASS_48, slab)
        if reuse:
            field.solver.step()
            field.solver.reset()
            field.solver.set_geometry(opened)
        p = np.zeros((20, 20, 20), np.float32)
        p[10, 10, 12] = 1
        field.start(p)
        for _ in range(60):
            field.solver.step()
        return [field.pressure((i, 10, 4)) for i in range(20)]

    np.testing.assert_allclose(run(True), run(False), atol=1e-7)


def test_far_field_box_must_be_in_open_air():
    solver = FDTDSolver(shape=(40, 40, 40), resolution=5e-3)
    solver.set_material_box(solver.register_material(FIBERGLASS_48), (14, 26), (14, 26), (14, 26))
    solver.add_boundary(PML(depth=8))
    with pytest.raises(ValueError, match="outside the PML"):
        solver.add_far_field_surface(5, [500.0])
    with pytest.raises(ValueError, match="material"):
        solver.add_far_field_surface(14, [500.0])
    solver.add_far_field_surface(10, [500.0])
