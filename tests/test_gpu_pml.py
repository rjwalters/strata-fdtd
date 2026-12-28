"""The absorbing layer of the torch solvers, which is the CPML of ``PML``.

Everything here runs with PyTorch on the CPU, so it needs no GPU.
"""

import numpy as np
import pytest

from strata_fdtd import PML, FDTDSolver, GaussianPulse, has_native_kernels

pytest.importorskip("torch", reason="the torch solvers need PyTorch")

import torch  # noqa: E402

from strata_fdtd.core.solver_gpu import (  # noqa: E402
    BatchedGPUFDTDSolver,
    GPUFDTDSolver,
    _TorchCPML,
)
from strata_fdtd.materials import FIBERGLASS_48, WATER_20C  # noqa: E402

OFFSETS = [(6, 0, 0), (6, 6, 0), (6, 6, 6)]
BANDS = [(500, 500), (1000, 1000), (2000, 2000)]
AIR = {"c": 343.0, "rho": 1.204}
NATIVE = pytest.param("native", marks=pytest.mark.skipif(not has_native_kernels(), reason="needs native kernels"))


def db(x):
    return 20 * np.log10(np.abs(x))


def probe_cells(n):
    m = n // 2
    return [tuple(m + x for x in offset) for offset in OFFSETS]


def echo(layer, free):
    """Echo of a run against the same run on a grid too large for any echo to return, in dB."""
    return db(np.abs(layer - free).max(axis=-1) / np.abs(free).max(axis=-1))


def fdtd_run(n, depth, duration):
    solver = FDTDSolver(shape=(n,) * 3, resolution=0.01, backend="native" if has_native_kernels() else "python")
    if depth:
        solver.add_boundary(PML(depth=depth))
    m = n // 2
    solver.add_source(GaussianPulse(position=(m,) * 3, frequency=2000))
    for k, cell in enumerate(probe_cells(n)):
        solver.add_probe(str(k), position=cell)
    solver.run(duration=duration)
    data = solver.get_probe_data()
    return np.array([data[str(k)] for k in range(len(OFFSETS))])


def torch_run(solver, cells, duration):
    """Pressure at ``cells`` over time, read from the field after every step.

    The batched solver returns one trace per band: (cells, bands, steps).
    """
    trace = [[] for _ in cells]
    batched = solver._p.dim() == 4
    for _ in range(int(np.ceil(duration / solver.dt))):
        solver.step()
        for k, cell in enumerate(cells):
            value = solver._p[(slice(None), *cell)] if batched else solver._p[cell]
            trace[k].append(value.cpu().numpy().copy() if batched else value.item())
    return np.array(trace).transpose(0, 2, 1) if batched else np.array(trace)


def single_run(n, depth, duration):
    """A pulse as wide as ``GaussianPulse(frequency=2000)``: ``GPUGaussianPulse`` and the
    bands define their bandwidth as half of what ``GaussianPulse`` does."""
    m = n // 2
    solver = GPUFDTDSolver(shape=(n,) * 3, resolution=0.01, device="cpu", pml_layers=depth)
    solver.add_source(position=(m,) * 3, frequency=2000, bandwidth=1000)
    return torch_run(solver, probe_cells(n), duration)


def batched_run(n, depth, duration):
    m = n // 2
    solver = BatchedGPUFDTDSolver(
        shape=(n,) * 3, resolution=0.01, bands=BANDS, source_position=(m,) * 3,
        device="cpu", pml_layers=depth,
    )
    return torch_run(solver, probe_cells(n), duration)


RUNS = {"FDTDSolver": fdtd_run, "GPUFDTDSolver": single_run, "BatchedGPUFDTDSolver": batched_run}


@pytest.mark.parametrize("solver", RUNS)
def test_echo_below_60_db(solver):
    """10 cells bring the echo below -60 dB along an axis, a face diagonal and a corner."""
    levels = echo(RUNS[solver](56, 10, 0.0024), RUNS[solver](100, 0, 0.0024))
    assert np.all(levels < -60), levels


def start(solvers, shape):
    """The same random pressure in every torch solver, ``band + 1`` times it in each band."""
    p = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    for solver in solvers:
        bands = solver._p.shape[0] if solver._p.dim() == 4 else 1
        solver._p[...] = solver._p.new_tensor(np.stack([p * (b + 1) for b in range(bands)]))
    return p


def advance(solvers, steps):
    for _ in range(steps):
        for solver in solvers:
            solver.step()


def assert_close(got, want):
    """Equal to float32 tolerance: the rounding of a few hundred updates, against the field's size."""
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-4 * np.abs(want).max())


def assert_fields_agree(solvers, steps):
    """Every torch solver ends at the FDTDSolver's fields, per band."""
    fdtd, *torch_solvers = solvers
    p = start(torch_solvers, fdtd.shape)
    fdtd.p[:] = p
    advance(solvers, steps)
    for solver in torch_solvers:
        fields = solver._p.cpu().numpy()
        for band in range(fields.shape[0] if fields.ndim == 4 else 1):
            assert_close(fields[band] if fields.ndim == 4 else fields, (band + 1) * fdtd.p)
    single = torch_solvers[0]
    for name in ("vx", "vy", "vz"):
        assert_close(getattr(single, f"_{name}").cpu().numpy(), getattr(fdtd, name))


@pytest.mark.parametrize("backend", ["python", NATIVE])
def test_layer_matches_fdtd_solver(backend):
    """With the same timestep and layer, the torch solvers give the fields of FDTDSolver."""
    shape, dx, depth = (30, 28, 26), 2e-3, 8
    fdtd = FDTDSolver(shape=shape, resolution=dx, courant=0.5, backend=backend, **AIR)
    fdtd.add_boundary(PML(depth=depth))
    single = GPUFDTDSolver(shape, dx, device="cpu", pml_layers=depth, **AIR)
    batched = BatchedGPUFDTDSolver(
        shape, dx, bands=[(500, 250), (2000, 1000)], device="cpu", pml_layers=depth, **AIR)
    batched._evaluate_sources = lambda t: np.zeros(2, np.float32)
    assert single.dt == fdtd.dt == batched.dt
    assert_fields_agree((fdtd, single, batched), 500)


@pytest.mark.parametrize("backend", ["python", NATIVE])
def test_material_in_the_layer_matches_fdtd_solver(backend):
    """A porous block reaching into the layer: the layer's terms add to the air update,
    where the material updater can rescale them, as in FDTDSolver."""
    shape, dx, depth = (30, 28, 26), 2e-3, 8
    block = np.zeros(shape, bool)
    block[:12, 8:20, 6:22] = True
    fdtd = FDTDSolver(shape=shape, resolution=dx, courant=0.5, backend=backend, **AIR)
    fdtd.set_material_region(block, fdtd.register_material(FIBERGLASS_48))
    fdtd.add_boundary(PML(depth=depth))
    single = GPUFDTDSolver(shape, dx, device="cpu", pml_layers=depth, **AIR)
    batched = BatchedGPUFDTDSolver(
        shape, dx, bands=[(500, 250), (2000, 1000)], device="cpu", pml_layers=depth, **AIR)
    batched._evaluate_sources = lambda t: np.zeros(2, np.float32)
    for solver in (single, batched):
        solver.add_material(FIBERGLASS_48, block)
    assert_fields_agree((fdtd, single, batched), 500)


def make_torch_solver(batched, **kwargs):
    shape, bands = (16, 14, 12), [(2000, 1000)]
    if batched:
        return BatchedGPUFDTDSolver(shape, 2e-3, bands=bands, device="cpu", **kwargs)
    return GPUFDTDSolver(shape, 2e-3, device="cpu", **kwargs)


def layer_tensors(layer):
    return [t for axis in layer._layers for kind in ("velocity", "pressure")
            for t in (*axis[kind]["b"], *axis[kind]["a"])]


def memory_variables(layer):
    return [axis[kind]["psi"] for axis in layer._layers for kind in ("velocity", "pressure")]


def test_layer_is_the_pml_profile():
    """The layer's coefficients are those ``PML`` works out for the same grid and timestep."""
    shape, dx, depth = (30, 28, 26), 2e-3, 8
    fdtd = FDTDSolver(shape=shape, resolution=dx, courant=0.5, backend="python", **AIR)
    pml = PML(depth=depth, max_sigma=2000.0)
    pml.initialize(fdtd)
    single = GPUFDTDSolver(shape, dx, device="cpu", pml_layers=depth, pml_max_sigma=2000.0, **AIR)
    for axis, (layer, reference) in enumerate(zip(single._pml._layers, pml._layers, strict=True)):
        assert reference["axis"] == axis
        for kind in ("velocity", "pressure"):
            for side in range(2):
                rows = slice(side * depth, (side + 1) * depth)
                for name, values in (("b", reference[kind][0]), ("a", reference[kind][1])):
                    assert torch.equal(layer[kind][name][side].flatten(), torch.from_numpy(values[rows]))


@pytest.mark.parametrize("batched", [False, True])
def test_layer_follows_a_reduced_timestep(batched):
    """A material that lowers the timestep leaves a layer built for the new one."""
    solver = make_torch_solver(batched, pml_layers=4)
    before, stale = solver.dt, layer_tensors(solver._pml)
    solver.add_material(WATER_20C, np.ones(solver.shape, bool))
    assert solver.dt < 0.5 * before
    fresh = _TorchCPML(solver.shape, solver.resolution, solver.c, solver.dt, solver.pml_layers,
                       solver._coeff_v, solver._coeff_p, device="cpu", batch=solver.n_bands if batched else None)
    assert solver._pml.dt == fresh.dt
    assert all(torch.equal(x, y) for x, y in zip(layer_tensors(solver._pml), layer_tensors(fresh), strict=True))
    assert any(not torch.equal(x, y) for x, y in zip(stale, layer_tensors(solver._pml), strict=True))


@pytest.mark.parametrize("batched", [False, True])
def test_reset_clears_the_layer(batched):
    """A run after reset() reproduces the first one, from empty memory variables."""
    solver = make_torch_solver(batched, pml_layers=4)
    p = start([solver], solver.shape)

    def run():
        for _ in range(300):
            solver.step()
        return solver._p.clone()

    first = run()
    assert any(psi.count_nonzero() for psi in memory_variables(solver._pml))
    solver.reset()
    assert not any(psi.count_nonzero() for psi in memory_variables(solver._pml))
    solver._p[...] = solver._p.new_tensor(p)
    assert torch.equal(first, run())


@pytest.mark.parametrize("batched", [False, True])
def test_layer_knobs_have_an_effect(batched):
    """pml_order, pml_max_sigma and pml_r_target each change the absorption profile."""
    base = layer_tensors(make_torch_solver(batched, pml_layers=4)._pml)
    for knobs in ({"pml_order": 2}, {"pml_max_sigma": 300.0}, {"pml_r_target": 1e-8}):
        other = layer_tensors(make_torch_solver(batched, pml_layers=4, **knobs)._pml)
        assert any(not torch.equal(x, y) for x, y in zip(base, other, strict=True)), knobs


def test_no_layer_gives_rigid_edges():
    """pml_layers=0 keeps the rigid edges of FDTDSolver, which reflect everything."""
    shape, dx = (24,) * 3, 2e-3
    rigid = GPUFDTDSolver(shape, dx, device="cpu", **AIR)
    absorbing = GPUFDTDSolver(shape, dx, device="cpu", pml_layers=5, **AIR)
    fdtd = FDTDSolver(shape=shape, resolution=dx, courant=0.5, backend="python", **AIR)
    assert rigid._pml is None and not rigid._pml_enabled
    r = np.indices(shape) - (np.array(shape) - 1)[:, None, None, None] / 2
    blob = np.exp(-(r**2).sum(0) / 18.0).astype(np.float32)
    for solver in (rigid, absorbing):
        solver._p[...] = solver._p.new_tensor(blob)
    fdtd.p[:] = blob
    advance((fdtd, rigid, absorbing), 600)
    assert_close(rigid.get_pressure_field(), fdtd.p)
    assert np.abs(rigid._p.cpu().numpy()).max() > 10 * np.abs(absorbing._p.cpu().numpy()).max()


@pytest.mark.parametrize("batched", [False, True])
def test_layer_depth_errors(batched):
    """The depth is checked before anything is allocated."""
    with pytest.raises(ValueError, match="pml_layers must be non-negative"):
        make_torch_solver(batched, pml_layers=-1)
    for depth in (6, 10):
        with pytest.raises(ValueError, match="too large for grid shape"):
            make_torch_solver(batched, pml_layers=depth)
    assert make_torch_solver(batched, pml_layers=5).pml_layers == 5


@pytest.mark.parametrize("batched", [False, True])
def test_layer_knob_errors(batched):
    """Values that made no sense for the sponge make none for the layer."""
    for knobs, message in (
        ({"pml_layers": 4, "pml_r_target": 0.0}, "pml_r_target must be in range"),
        ({"pml_layers": 4, "pml_r_target": 1.0}, "pml_r_target must be in range"),
        ({"pml_layers": 4, "pml_order": 0}, "pml_order must be >= 1"),
        ({"pml_layers": 4, "pml_max_sigma": 0.0}, "pml_max_sigma must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            make_torch_solver(batched, **knobs)


@pytest.mark.parametrize("batched", [False, True])
def test_memory_usage_counts_the_layer(batched):
    """Each axis keeps two memory variables over both of its slabs, per band."""
    bands, n, depth = 3, 30, 6
    if batched:
        bare = BatchedGPUFDTDSolver((n,) * 3, 2e-3, bands=[(2000, 1000)] * bands, device="cpu")
        layer = BatchedGPUFDTDSolver((n,) * 3, 2e-3, bands=[(2000, 1000)] * bands, device="cpu",
                                     pml_layers=depth)
    else:
        bands = 1
        bare = GPUFDTDSolver((n,) * 3, 2e-3, device="cpu")
        layer = GPUFDTDSolver((n,) * 3, 2e-3, device="cpu", pml_layers=depth)
    extra = (layer.memory_usage_mb() - bare.memory_usage_mb()) * 2**20
    variables = 3 * 2 * 2 * depth * n * n * 4 * bands
    coefficients = 3 * 2 * 2 * 2 * depth * 4
    assert extra == pytest.approx(variables + coefficients)
