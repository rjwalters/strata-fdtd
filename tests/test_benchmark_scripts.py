"""The scripts in ``benchmarks/`` must keep working against the installed package.

Nothing imports them, so a module move inside ``strata_fdtd`` leaves them broken
unnoticed (issue #125). Each script is imported in a fresh interpreter the way
``python benchmarks/<script>.py`` does, which also catches a ``sys.path`` entry
that shadows the compiled kernels with the ``src/`` tree of a non-editable build.
"""

from __future__ import annotations

import ast
import importlib
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from strata_fdtd.core.dispersion import check_passive

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
SCRIPTS = sorted(BENCHMARKS_DIR.glob("*.py"))
SCRIPT_IDS = [script.name for script in SCRIPTS]


def _load(script: str) -> dict[str, Any]:
    """Import a benchmark script as a module without running its ``main()``."""
    return runpy.run_path(str(BENCHMARKS_DIR / script), run_name=script)


def test_benchmarks_discovered() -> None:
    assert {"benchmark_ade.py", "benchmark_gpu_pml.py", "benchmark_hdf5.py", "profile_fdtd.py"} <= {
        script.name for script in SCRIPTS
    }


@pytest.mark.parametrize("script", SCRIPTS, ids=SCRIPT_IDS)
def test_script_imports_in_a_fresh_interpreter(script: Path) -> None:
    """``run_name`` is not ``__main__``, so the script's ``main()`` is not called."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1], run_name='benchmark_import_check')",
            str(script),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"{script.name} failed to import:\n{proc.stderr}"


def _is_strata_module(name: str) -> bool:
    return name == "strata_fdtd" or name.startswith("strata_fdtd.")


def _strata_imports(tree: ast.AST) -> list[tuple[str, str | None]]:
    """Every ``strata_fdtd`` name a script imports, at any depth.

    Imports inside a ``try`` body are left out: the script already handles
    their failure.
    """
    guarded: set[int] = set()
    for attempt in (node for node in ast.walk(tree) if isinstance(node, ast.Try)):
        for statement in attempt.body:
            guarded.update(
                id(node)
                for node in ast.walk(statement)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            )

    found = []
    for node in ast.walk(tree):
        if id(node) in guarded:
            continue
        if isinstance(node, ast.Import):
            found.extend((alias.name, None) for alias in node.names if _is_strata_module(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module and _is_strata_module(node.module):
            found.extend((node.module, alias.name) for alias in node.names)
    return found


@pytest.mark.parametrize("script", SCRIPTS, ids=SCRIPT_IDS)
def test_every_strata_import_resolves(script: Path) -> None:
    """Importing a script skips the imports inside its functions; resolve them all."""
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

    broken = []
    for module_name, attribute in _strata_imports(tree):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            broken.append(f"{module_name} ({exc})")
            continue
        if attribute is not None and not hasattr(module, attribute):
            broken.append(f"{module_name}.{attribute}")

    assert not broken, f"{script.name} imports missing name(s): {broken}"


@pytest.mark.parametrize(
    ("n_debye", "n_lorentz"),
    [(1, 0), (2, 0), (4, 0), (6, 0), (0, 1), (0, 2), (0, 4), (2, 2), (4, 2)],
)
def test_ade_benchmark_materials_are_passive(n_debye: int, n_lorentz: int) -> None:
    """The solver refuses poles that would amplify sound; the materials must pass."""
    material = _load("benchmark_ade.py")["create_test_material"](n_debye, n_lorentz)
    check_passive(material)


def test_gpu_benchmark_functions_run_on_a_small_grid() -> None:
    """Without a GPU the script exits before measuring, so call its functions."""
    pytest.importorskip("torch")

    benchmark_gpu_pml = _load("benchmark_gpu_pml.py")
    single = benchmark_gpu_pml["run_single_band_benchmark"](
        (16, 16, 16), pml_layers=4, n_steps=5, warmup_steps=1
    )
    assert single.time_ms > 0
    assert single.cells_per_sec > 0
    assert single.memory_mb > 0

    batched = benchmark_gpu_pml["run_batched_benchmark"](
        (16, 16, 16), n_bands=2, pml_layers=4, n_steps=5, warmup_steps=1
    )
    assert batched.time_ms > 0
    assert batched.n_bands == 2

    memory = benchmark_gpu_pml["benchmark_memory_usage"](quick=True)
    assert {result.n_bands for result in memory} == {None, 1, 4}
    assert all(result.memory_mb > 0 for result in memory)
