"""The NumPy and compiled backends of the electromagnetic solver.

``tests/test_em.py`` runs its physics checks on each backend; this file
compares the two directly and checks which one does the work.
"""

import importlib.util
import sys

import numpy as np
import pytest

import strata_fdtd
from strata_fdtd.core.solver import has_native_kernels
from strata_fdtd.em import (
    EMPML,
    DebyePole,
    Dielectric,
    ElectricDipole,
    EMFDTDSolver,
    GaussianPulse,
    LorentzPole,
    PlaneWave,
)
from strata_fdtd.em import solver as solver_module

needs_kernels = pytest.mark.skipif(not has_native_kernels(), reason="Native kernels not available")

# Largest difference between the backends, relative to the largest value of the field
AGREEMENT = 1e-12

MATERIALS = (
    Dielectric("dielectric", eps_r=4.0),
    Dielectric("magnetic", mu_r=3.0),
    Dielectric("fast", eps_r=0.7, mu_r=0.9),  # lowers the timestep
    Dielectric("conductive", eps_r=2.0, sigma=0.05),
    Dielectric(
        "dispersive",
        eps_r=2.0,
        poles=(DebyePole(2.0, 2e-11), LorentzPole(1.0, 2 * np.pi * 12e9, 2 * np.pi * 3e9)),
    ),
)


def build(backend, shape, electric, magnetic, pml):
    """A grid of mixed media with random fields in the given components."""
    rng = np.random.default_rng(7)
    solver = EMFDTDSolver(shape=shape, resolution=1e-3, backend=backend)
    media = rng.integers(len(MATERIALS) + 1, size=shape)  # 0 stays vacuum
    for number, material in enumerate(MATERIALS, start=1):
        solver.set_material(material, media == number)
    if pml:
        solver.add_boundary(EMPML(depth=4, alpha_max=1e9, kappa_max=3.0))
    centre = tuple(n // 2 * solver.dx for n in shape)
    for c in electric:
        inside = solver._e_interior[c]
        solver.E[c][inside] = rng.standard_normal(solver.E[c][inside].shape)
        solver.add_source(ElectricDipole("xyz"[c], centre, GaussianPulse(10e9)))
    for c in magnetic:
        solver.H[c] = rng.standard_normal(shape) / 377.0
    solver.D[:] = solver.eps * solver.E
    return solver


ALL = (0, 1, 2)
CASES = {
    "1d-x": ((200, 1, 1), ALL, ALL),
    "1d-y": ((1, 200, 1), ALL, ALL),
    "1d-z": ((1, 1, 200), ALL, ALL),
    "2d-tmz": ((48, 36, 1), (2,), (0, 1)),
    "2d-tez": ((48, 36, 1), (0, 1), (2,)),
    "2d-xz": ((48, 1, 36), ALL, ALL),
    "2d-yz": ((1, 48, 36), ALL, ALL),
    "3d": ((18, 15, 12), ALL, ALL),
    "3d-thin": ((2, 9, 3), ALL, ALL),
    # large enough for the kernels to share it between threads
    "3d-threaded": ((40, 36, 32), ALL, ALL),
    "2d-threaded": ((256, 160, 1), ALL, ALL),
}


@needs_kernels
@pytest.mark.parametrize("pml", [False, True], ids=["walls", "pml"])
@pytest.mark.parametrize("case", CASES)
def test_backends_agree(case, pml):
    shape, electric, magnetic = CASES[case]
    python = build("python", shape, electric, magnetic, pml)
    native = build("native", shape, electric, magnetic, pml)
    python.run(steps=60)
    native.run(steps=60)
    assert native.dt == python.dt
    for name in ("E", "H", "D"):
        expected, actual = getattr(python, name), getattr(native, name)
        scale = np.abs(expected).max()
        assert np.isfinite(scale) and scale > 0
        assert np.abs(actual - expected).max() <= AGREEMENT * scale, name
    # the two 2D polarisations stay apart
    assert not native.E[[c for c in ALL if c not in electric]].any()
    assert not native.H[[c for c in ALL if c not in magnetic]].any()


class Recorder:
    """Stands in for the extension, listing the kernels that are called."""

    def __init__(self, module):
        self.module = module
        self.calls = []

    def __getattr__(self, name):
        kernel = getattr(self.module, name)

        def call(*args):
            self.calls.append(name)
            return kernel(*args)

        return call


def refuse(*args, **kwargs):
    raise AssertionError("NumPy update used by the native backend")


@needs_kernels
@pytest.mark.parametrize(
    "pml,expected",
    [
        (False, ["em_update_h", "em_update_d", "em_update_e"]),
        (
            True,
            ["em_differences"] * 3
            + ["em_curl_h"]
            + ["em_differences"] * 3
            + ["em_curl_d", "em_update_e"],
        ),
    ],
    ids=["walls", "pml"],
)
def test_native_backend_runs_the_compiled_kernels(monkeypatch, pml, expected):
    recorder = Recorder(solver_module._kernels)
    monkeypatch.setattr(solver_module, "_kernels", recorder)
    monkeypatch.setattr(EMFDTDSolver, "_difference", refuse)
    monkeypatch.setattr(EMFDTDSolver, "_curl", refuse)
    solver = EMFDTDSolver(shape=(12, 10, 8), resolution=1e-3, backend="native")
    if pml:
        solver.add_boundary(EMPML(depth=3))
    assert solver.using_native
    solver.step()
    assert recorder.calls == expected


@needs_kernels
def test_python_backend_leaves_the_kernels_alone(monkeypatch):
    recorder = Recorder(solver_module._kernels)
    monkeypatch.setattr(solver_module, "_kernels", recorder)
    solver = EMFDTDSolver(shape=(12, 10, 8), resolution=1e-3, backend="python")
    solver.add_boundary(EMPML(depth=2))
    # The wave steps its own incident grid, which must also honor backend="python".
    solver.add_source(PlaneWave("z", "+x", ((3e-3, 5e-3),) * 3, GaussianPulse(10e9)))
    solver.step()
    assert not solver.using_native
    assert recorder.calls == []


@needs_kernels
def test_auto_backend_prefers_the_kernels():
    assert EMFDTDSolver(shape=(8, 1, 1), resolution=1e-3).using_native
    assert EMFDTDSolver(shape=(8, 1, 1), resolution=1e-3, backend="auto").using_native


@needs_kernels
@pytest.mark.parametrize("name", ["E", "H", "D"])
def test_kernels_refuse_arrays_they_would_have_to_copy(name):
    solver = EMFDTDSolver(shape=(8, 6, 4), resolution=1e-3, backend="native")
    setattr(solver, name, getattr(solver, name).astype(np.float32))
    with pytest.raises(TypeError):
        solver.step()


@pytest.mark.parametrize("backend", ["gpu", "numpy", "Native", "", None])
def test_unknown_backend_is_refused(backend):
    with pytest.raises(ValueError, match="backend"):
        EMFDTDSolver(shape=(8, 1, 1), resolution=1e-3, backend=backend)


def test_solver_without_the_extension(monkeypatch):
    """Load the solver module afresh with the import of the kernels failing."""
    monkeypatch.setitem(sys.modules, "strata_fdtd._kernels", None)
    monkeypatch.delattr(strata_fdtd, "_kernels", raising=False)
    spec = importlib.util.spec_from_file_location(
        "strata_fdtd.em._solver_without_kernels", solver_module.__file__
    )
    bare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bare)

    for kwargs in ({}, {"backend": "auto"}, {"backend": "python"}):
        solver = bare.EMFDTDSolver(shape=(8, 1, 1), resolution=1e-3, **kwargs)
        solver.step()
        assert not solver.using_native
    with pytest.raises(ImportError, match="Native FDTD kernels not available"):
        bare.EMFDTDSolver(shape=(8, 1, 1), resolution=1e-3, backend="native")
