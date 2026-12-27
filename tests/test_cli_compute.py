"""Tests for the fdtd-compute command-line tool."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

from strata_fdtd.cli.compute import main
from strata_fdtd.core.solver import get_native_info, has_native_kernels, set_native_num_threads
from strata_fdtd.io import HDF5ResultReader

SIM_SCRIPT = textwrap.dedent(
    """
    from strata_fdtd import FDTDSolver, GaussianPulse

    solver = FDTDSolver(shape=(12, 12, 12), resolution=2e-3)
    solver.add_source(GaussianPulse(position=(0.012, 0.012, 0.012), frequency=20e3))
    solver.add_probe("probe", position=(0.02, 0.012, 0.012))
    duration = 5 * solver.dt
    """
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _write(tmp_path: Path, name: str, content: str) -> Path:
    script = tmp_path / name
    script.write_text(textwrap.dedent(content))
    return script


def test_run_writes_snapshots_and_reports_success(runner: CliRunner, tmp_path: Path) -> None:
    script = _write(tmp_path, "sim.py", SIM_SCRIPT)
    output = tmp_path / "out.h5"

    result = runner.invoke(
        main,
        [str(script), "--output", str(output), "--snapshot-interval", "2"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    assert "Simulation complete!" in result.output
    assert "Grid          12 × 12 × 12" in result.output
    assert output.exists()
    with HDF5ResultReader(output) as reader:
        # Steps 0, 2 and 4 of the five-step run are stored as snapshots.
        assert reader.get_num_snapshots() == 3
        assert len(reader.load_probe("probe")) == 5


def test_dry_run_reports_parameters_without_running(runner: CliRunner, tmp_path: Path) -> None:
    script = _write(tmp_path, "sim.py", SIM_SCRIPT)
    output = tmp_path / "dry.h5"

    result = runner.invoke(main, [str(script), "--output", str(output), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "Duration      5 steps" in result.output
    assert "Dry run - simulation not executed" in result.output
    assert not output.exists()


@pytest.mark.skipif(
    not (has_native_kernels() and get_native_info()["has_openmp"]),
    reason="needs the native kernels built with OpenMP",
)
def test_threads_option_sets_native_thread_count(runner: CliRunner, tmp_path: Path) -> None:
    script = _write(tmp_path, "sim.py", SIM_SCRIPT)
    previous = get_native_info()["num_threads"]
    try:
        result = runner.invoke(
            main,
            [str(script), "--output", str(tmp_path / "threads.h5"), "--threads", "3"],
        )

        assert result.exit_code == 0, result.output
        assert "Backend       native (3 threads)" in result.output
        assert get_native_info()["num_threads"] == 3
    finally:
        set_native_num_threads(previous)


def test_script_without_solver_fails(runner: CliRunner, tmp_path: Path) -> None:
    script = _write(tmp_path, "no_solver.py", "from strata_fdtd import FDTDSolver\nsim = FDTDSolver(shape=(8, 8, 8), resolution=1e-3)\n")

    result = runner.invoke(main, [str(script)])

    assert result.exit_code == 1
    assert "Script must define a 'solver' variable" in result.output


def test_blocked_import_fails_with_security_error(runner: CliRunner, tmp_path: Path) -> None:
    script = _write(tmp_path, "imports_os.py", "import os\n")

    result = runner.invoke(main, [str(script)])

    assert result.exit_code == 1
    assert "Security Error: Import of 'os' is not allowed" in result.output
