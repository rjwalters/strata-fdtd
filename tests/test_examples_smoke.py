"""Smoke and API validation tests for all example scripts and README snippets.

Ensures every example under ``examples/**/*.py`` and the ``README.md`` Quick
Start block compile cleanly, contain no stale pre-migration module imports,
and execute end-to-end against the current ``strata_fdtd`` API in < 15 seconds.
"""

from __future__ import annotations

import ast
import re
import runpy
import sys
from pathlib import Path

import pytest

from strata_fdtd import (
    CircularMembraneSource,
    FDTDSolver,
    GaussianPulse,
    NonuniformGrid,
    UniformGrid,
)
from strata_fdtd.em import EMFDTDSolver
from strata_fdtd.io import HDF5ResultReader

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"

# Removed top-level module paths from before the subpackage reorganization.
STALE_MODULES = frozenset(
    {
        "metamaterial",
        "strata_fdtd.grid",
        "strata_fdtd.sdf",
        "strata_fdtd.fdtd",
        "strata_fdtd.fdtd_gpu",
        "strata_fdtd.parametric",
        "strata_fdtd.export",
        "strata_fdtd.loudspeaker",
        "strata_fdtd.resonator",
    }
)


def _discover_example_scripts() -> list[Path]:
    return sorted(EXAMPLES_DIR.rglob("*.py"))


# These print a table instead of writing an HDF5 results file.
PRINTS_ONLY = {
    "two_way_monitor_spinorama.py",
    "loudspeaker_response.py",
    "em/plane_wave_1d.py",
    "em/dielectric_slab.py",
    "em/cylinder_scattering.py",
}

EXAMPLE_SCRIPTS = _discover_example_scripts()
EXAMPLE_IDS = [str(p.relative_to(EXAMPLES_DIR)) for p in EXAMPLE_SCRIPTS]


def _find_stale_imports(tree: ast.AST) -> list[str]:
    """Return any stale module paths imported in an AST."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for stale in STALE_MODULES:
                    if alias.name == stale or alias.name.startswith(f"{stale}."):
                        found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for stale in STALE_MODULES:
                if node.module == stale or node.module.startswith(f"{stale}."):
                    found.append(node.module)
    return found


def test_examples_discovered() -> None:
    """Ensure all expected top-level and CSG examples are discovered."""
    rel_names = {str(p.relative_to(EXAMPLES_DIR)) for p in EXAMPLE_SCRIPTS}
    expected = {
        "basic_pulse.py",
        "frequency_sweep.py",
        "material_sphere.py",
        "multiple_probes.py",
        "nonuniform_grid.py",
        "organ_pipes.py",
        "pzt_transducer.py",
        "sealed_subwoofer.py",
        "waveguide.py",
        "sdf_csg/helmholtz_resonator.py",
        "sdf_csg/metamaterial_unit_cell.py",
        "sdf_csg/ported_enclosure.py",
        "em/plane_wave_1d.py",
        "em/dielectric_slab.py",
        "em/cylinder_scattering.py",
    }
    assert expected.issubset(rel_names)


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=EXAMPLE_IDS)
def test_example_syntax_and_imports(script_path: Path) -> None:
    """Every example script must parse cleanly and avoid stale module paths."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    stale = _find_stale_imports(tree)
    assert not stale, f"{script_path} imports stale module(s): {stale}"


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=EXAMPLE_IDS)
def test_example_smoke_execution(
    script_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute each example end-to-end with capped timesteps in an isolated temp dir."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)

    if script_path.name == "sealed_subwoofer.py":
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(script_path),
                "--resolution",
                "0.025",
                "--duration",
                "0.0002",
                "--output",
                str(tmp_path / "sealed_subwoofer_results.h5"),
            ],
        )
    else:
        monkeypatch.setattr(sys, "argv", [str(script_path)])

    orig_run = FDTDSolver.run
    max_smoke_steps = 5

    def _fast_run(
        self: FDTDSolver,
        duration: float | None = None,
        *args,
        steps: int | None = None,
        **kwargs,
    ) -> None:
        if duration is not None:
            capped_duration = min(duration, max_smoke_steps * self.dt)
            return orig_run(self, capped_duration, *args, **kwargs)
        if steps is not None:
            return orig_run(
                self,
                duration,
                *args,
                steps=min(steps, max_smoke_steps),
                **kwargs,
            )
        return orig_run(self, duration, *args, **kwargs)

    monkeypatch.setattr(FDTDSolver, "run", _fast_run)

    orig_em_run = EMFDTDSolver.run

    def _fast_em_run(
        self: EMFDTDSolver, duration: float | None = None, *args, steps: int | None = None, **kwargs
    ):
        if duration is not None:
            return orig_em_run(self, min(duration, max_smoke_steps * self.dt), *args, **kwargs)
        return orig_em_run(
            self,
            duration,
            *args,
            steps=min(steps, max_smoke_steps) if steps is not None else None,
            **kwargs,
        )

    monkeypatch.setattr(EMFDTDSolver, "run", _fast_em_run)

    # Coarsen 100+ cell CSG voxelization grids during smoke runs so pure-Python
    # CI runners stay well below the 15-second budget while still exercising
    # real 3D SDF evaluation and voxelization.
    if script_path.parent.name == "sdf_csg":
        orig_grid_init = UniformGrid.__init__

        def _coarse_grid_init(
            self: UniformGrid,
            shape: tuple[int, int, int],
            resolution: float,
        ) -> None:
            max_dim = max(shape)
            if max_dim > 32:
                scale = max_dim / 32.0
                coarse_shape = (
                    max(8, int(round(shape[0] / scale))),
                    max(8, int(round(shape[1] / scale))),
                    max(8, int(round(shape[2] / scale))),
                )
                orig_grid_init(self, shape=coarse_shape, resolution=resolution * scale)
            else:
                orig_grid_init(self, shape=shape, resolution=resolution)

        monkeypatch.setattr(UniformGrid, "__init__", _coarse_grid_init)

    runpy.run_path(str(script_path), run_name="__main__")

    # Solver examples write an HDF5 results file; verify it is readable.
    h5_files = list(tmp_path.glob("*.h5"))
    if (
        script_path.parent.name != "sdf_csg"
        and str(script_path.relative_to(EXAMPLES_DIR)) not in PRINTS_ONLY
    ):
        assert h5_files, f"Expected HDF5 output from {script_path.name}"
        with HDF5ResultReader(h5_files[0]) as reader:
            meta = reader.get_metadata()
            assert "grid" in meta
            for probe_name in reader.get_probe_names():
                samples = reader.load_probe(probe_name)
                assert len(samples) > 0


def test_readme_quickstart_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extract and execute the README.md Quick Start block end-to-end."""
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(
        r"## Quick Start\s+```python\n(.*?)```",
        readme_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not locate Quick Start python block in README.md"

    code = match.group(1)
    tree = ast.parse(code, filename="README.md#QuickStart")
    assert not _find_stale_imports(tree)

    # Cap step count for fast CI execution while preserving the exact API calls.
    fast_code = code.replace("steps=1000", "steps=10")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    exec(compile(fast_code, "README.md#QuickStart", "exec"), namespace)

    results_path = tmp_path / "results.h5"
    assert results_path.exists()
    with HDF5ResultReader(results_path) as reader:
        samples = reader.load_probe("output")
        assert len(samples) == 10


def test_csg_readme_snippets_have_no_stale_imports() -> None:
    """Verify all python code blocks in examples/sdf_csg/README.md parse without stale imports."""
    csg_readme = (EXAMPLES_DIR / "sdf_csg" / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", csg_readme, flags=re.DOTALL)
    assert blocks, "Expected python snippets in examples/sdf_csg/README.md"
    for idx, block in enumerate(blocks):
        tree = ast.parse(block, filename=f"examples/sdf_csg/README.md#block{idx}")
        stale = _find_stale_imports(tree)
        assert not stale, f"Stale imports in examples/sdf_csg/README.md block {idx}: {stale}"


def test_csg_visualize_headless_agg_does_not_call_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless Agg backend should render and close figures without calling plt.show()."""
    import importlib.util
    import types

    calls: list[str] = []

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.get_backend = lambda: "Agg"  # type: ignore[attr-defined]
    fake_pyplot = types.ModuleType("matplotlib.pyplot")
    for fn_name in (
        "figure",
        "imshow",
        "xlabel",
        "ylabel",
        "title",
        "colorbar",
        "grid",
        "tight_layout",
    ):
        setattr(fake_pyplot, fn_name, lambda *a, _n=fn_name, **kw: calls.append(_n))
    fake_pyplot.show = lambda *a, **kw: calls.append("show")  # type: ignore[attr-defined]
    fake_pyplot.close = lambda *a, **kw: calls.append("close")  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_pyplot  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_pyplot)

    spec = importlib.util.spec_from_file_location(
        "_ported_enclosure_smoke",
        EXAMPLES_DIR / "sdf_csg" / "ported_enclosure.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    geometry, _ = module.create_ported_enclosure()
    small_grid = UniformGrid(shape=(10, 10, 15), resolution=0.02)
    module.visualize_cross_section(geometry, small_grid, plane="xz", slice_position=0.5)

    assert "show" not in calls
    assert "close" in calls


def test_nonuniform_physical_positions_and_membrane_hdf5(tmp_path: Path) -> None:
    """Verify physical-coordinate probes on NonuniformGrid and membrane HDF5 output."""
    grid = NonuniformGrid.from_stretch(
        shape=(20, 20, 20),
        base_resolution=1e-3,
        stretch_x=1.05,
        stretch_y=1.05,
        stretch_z=1.05,
        center_fine=True,
    )
    extent = grid.physical_extent()
    solver = FDTDSolver(grid=grid)
    solver.add_source(
        GaussianPulse(
            position=(extent[0] * 0.5, extent[1] * 0.5, extent[2] * 0.5),
            frequency=10e3,
        )
    )
    solver.add_probe("edge", position=(extent[0] * 0.9, extent[1] * 0.5, extent[2] * 0.5))
    solver.run(steps=3)
    assert len(solver.get_probe_data("edge")["edge"]) == 3

    # Verify CircularMembraneSource serializes cleanly via HDF5ResultWriter
    mem_solver = FDTDSolver(shape=(16, 16, 16), resolution=0.01)
    waveform = GaussianPulse(position=(0, 0, 0), frequency=100.0)
    mem_solver.add_source(
        CircularMembraneSource(
            center=(0.08, 0.08, 0.08),
            radius=0.03,
            normal_axis="y",
            waveform=waveform,
        )
    )
    mem_solver.add_probe("p1", position=(8, 4, 8))
    out_h5 = tmp_path / "membrane.h5"
    mem_solver.run(steps=4, output_file=str(out_h5))
    with HDF5ResultReader(out_h5) as reader:
        assert len(reader.load_probe("p1")) == 4

