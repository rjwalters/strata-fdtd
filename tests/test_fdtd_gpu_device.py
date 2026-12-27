"""Device selection and synchronization of the GPU solvers, with no GPU.

The solvers pick their backend from availability flags that PyTorch sets at
import. Patching those flags shows how each ``device`` request resolves on any
machine, so these tests need neither CUDA nor MPS. They sit apart from
``test_fdtd_gpu.py``, whose module-level skip would drop them wherever no GPU
is present.
"""

import pytest

from strata_fdtd.core import solver_gpu
from strata_fdtd.core.solver_gpu import BatchedGPUFDTDSolver, GPUFDTDSolver

SOLVERS = [GPUFDTDSolver, BatchedGPUFDTDSolver]
BACKENDS = ["cuda", "mps"]


def _make(solver_cls, **kwargs):
    """Build a tiny solver of either kind."""
    if solver_cls is BatchedGPUFDTDSolver:
        kwargs.setdefault("bands", [(500, 200)])
    return solver_cls(shape=(8, 8, 8), resolution=5e-3, **kwargs)


def _flags(monkeypatch, has_cuda, has_mps):
    """Set the availability flags the solvers choose their backend from."""
    monkeypatch.setattr(solver_gpu, "_HAS_CUDA", has_cuda)
    monkeypatch.setattr(solver_gpu, "_HAS_MPS", has_mps)


def _backend_module(torch, backend):
    return torch.cuda if backend == "cuda" else torch.mps


def _unexpected_sync():
    raise AssertionError("no GPU work to wait for")


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend PyTorch has neither CUDA nor MPS, whatever this machine has."""
    pytest.importorskip("torch")
    _flags(monkeypatch, False, False)


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture
def fake_gpu(backend, monkeypatch):
    """Pretend ``backend`` is present, with tensors allocated on the CPU.

    The solvers choose their backend from the module flags and allocate through
    ``solver_gpu._torch``, so the flags point at a GPU that is not there and
    ``_torch`` becomes a handle that accepts the GPU device name but hands out
    host tensors. Returns the real torch.
    """
    torch = pytest.importorskip("torch")

    class _Torch:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def zeros(*shape, device=None, dtype=None):
            return torch.zeros(*shape, dtype=dtype)

        @staticmethod
        def ones(*shape, device=None, dtype=None):
            return torch.ones(*shape, dtype=dtype)

        @staticmethod
        def tensor(data, device=None, dtype=None):
            return torch.tensor(data, dtype=dtype)

    _flags(monkeypatch, backend == "cuda", backend == "mps")
    monkeypatch.setattr(solver_gpu, "_torch", _Torch())
    return torch


class TestSelectDevice:
    """``_select_device`` resolves a request from the availability flags."""

    @pytest.mark.parametrize(
        "has_cuda, has_mps, expected",
        [
            (True, True, "cuda"),
            (True, False, "cuda"),
            (False, True, "mps"),
            (False, False, "cpu"),
        ],
    )
    def test_auto_prefers_cuda_then_mps(
        self, monkeypatch, has_cuda, has_mps, expected
    ):
        """'auto' should pick CUDA, else MPS, else CPU."""
        _flags(monkeypatch, has_cuda, has_mps)
        assert solver_gpu._select_device("auto") == expected

    def test_explicit_backend_when_available(self, monkeypatch):
        """An available backend should be returned as requested."""
        _flags(monkeypatch, True, True)
        assert solver_gpu._select_device("cuda") == "cuda"
        assert solver_gpu._select_device("mps") == "mps"

    def test_cuda_without_cuda_raises(self, monkeypatch):
        """Requesting CUDA without it should raise, not fall back to CPU."""
        _flags(monkeypatch, False, True)
        with pytest.raises(RuntimeError, match="CUDA backend not available"):
            solver_gpu._select_device("cuda")

    def test_mps_without_mps_raises(self, monkeypatch):
        """Requesting MPS without it should raise, not fall back to CPU."""
        _flags(monkeypatch, True, False)
        with pytest.raises(RuntimeError, match="MPS backend not available"):
            solver_gpu._select_device("mps")

    def test_cpu_needs_no_gpu(self, monkeypatch):
        """CPU should always be allowed."""
        _flags(monkeypatch, False, False)
        assert solver_gpu._select_device("cpu") == "cpu"

    @pytest.mark.parametrize("device", ["gpu", "cuda:0", "CUDA", ""])
    def test_unknown_device_raises(self, device):
        """An unrecognized name should raise instead of using the CPU."""
        with pytest.raises(ValueError, match="Unknown device"):
            solver_gpu._select_device(device)


class TestSolverDevice:
    """Both solvers honour ``device`` instead of quietly using the CPU."""

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_auto_uses_the_gpu(self, backend, fake_gpu, solver_cls):
        """With a GPU present, 'auto' should select it and report GPU use."""
        solver = _make(solver_cls)
        assert solver.device == backend
        assert solver.using_gpu is True

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_explicit_device_is_used(self, backend, fake_gpu, solver_cls):
        """Naming an available backend should select it."""
        assert _make(solver_cls, device=backend).device == backend

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_cpu_is_honoured_with_a_gpu_present(self, backend, fake_gpu, solver_cls):
        """device='cpu' should stay on the CPU even when a GPU exists."""
        solver = _make(solver_cls, device="cpu")
        assert solver.device == "cpu"
        assert solver.using_gpu is False

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_auto_without_gpu_runs_on_cpu(self, no_gpu, solver_cls):
        """With no GPU at all, 'auto' should run on the CPU."""
        solver = _make(solver_cls)
        assert solver.device == "cpu"
        assert solver.using_gpu is False

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_cuda_without_cuda_raises(self, no_gpu, solver_cls):
        """device='cuda' without CUDA should raise a clear error."""
        with pytest.raises(RuntimeError, match="CUDA backend not available"):
            _make(solver_cls, device="cuda")

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_mps_without_mps_raises(self, no_gpu, solver_cls):
        """device='mps' without MPS should raise a clear error."""
        with pytest.raises(RuntimeError, match="MPS backend not available"):
            _make(solver_cls, device="mps")

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_unknown_device_raises(self, no_gpu, solver_cls):
        """An unrecognized device should raise instead of using the CPU."""
        with pytest.raises(ValueError, match="Unknown device"):
            _make(solver_cls, device="gpu")


class TestSynchronize:
    """``run()`` waits for the GPU before it starts and after it steps."""

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_run_waits_before_and_after_the_steps(
        self, backend, fake_gpu, solver_cls, monkeypatch
    ):
        """The backend's synchronize should bracket the stepping loop."""
        events = []
        monkeypatch.setattr(
            _backend_module(fake_gpu, backend),
            "synchronize",
            lambda: events.append("synchronize"),
        )
        solver = _make(solver_cls)
        monkeypatch.setattr(solver, "step", lambda: events.append("step"))

        solver.run(steps=3)

        assert events == ["synchronize", "step", "step", "step", "synchronize"]

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_run_touches_only_the_selected_backend(
        self, backend, fake_gpu, solver_cls, monkeypatch
    ):
        """Real steps should synchronize the selected backend twice, never the other."""
        calls = []
        monkeypatch.setattr(
            _backend_module(fake_gpu, backend), "synchronize", lambda: calls.append(1)
        )
        other = "mps" if backend == "cuda" else "cuda"
        monkeypatch.setattr(
            _backend_module(fake_gpu, other), "synchronize", _unexpected_sync
        )
        _make(solver_cls).run(steps=2)
        assert calls == [1, 1]

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_synchronize_waits_on_the_backend(
        self, backend, fake_gpu, solver_cls, monkeypatch
    ):
        """synchronize() should wait on the solver's own backend."""
        calls = []
        monkeypatch.setattr(
            _backend_module(fake_gpu, backend),
            "synchronize",
            lambda: calls.append(backend),
        )
        _make(solver_cls).synchronize()
        assert calls == [backend]

    @pytest.mark.parametrize("solver_cls", SOLVERS)
    def test_cpu_waits_on_nothing(self, solver_cls, monkeypatch):
        """On the CPU, neither backend should be synchronized."""
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(torch.cuda, "synchronize", _unexpected_sync)
        monkeypatch.setattr(torch.mps, "synchronize", _unexpected_sync)
        _make(solver_cls, device="cpu").run(steps=2)
        _make(solver_cls, device="cpu").synchronize()
