"""Tests for the examples-gallery thumbnails and the script that generates them."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from strata_fdtd import FDTDSolver, GaussianPulse, NonuniformGrid, UniformGrid

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "strata-web" / "public" / "examples"
GENERATOR = REPO_ROOT / "scripts" / "generate_example_thumbnails.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

TINY_EXAMPLE = """
from strata_fdtd import FDTDSolver, GaussianPulse, UniformGrid

solver = FDTDSolver(grid=UniformGrid(shape=(12, 10, 8), resolution=1e-3))
solver.add_source(GaussianPulse(position=(0.006, 0.005, 0.004), frequency=40e3, amplitude=1000.0))
solver.run(duration=60e-6, output_file="results.h5")
"""


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_example_thumbnails", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == PNG_SIGNATURE, f"{path.name} is not a PNG"
    return struct.unpack(">II", header[16:24])


def _write_gallery(directory: Path, scripts: dict[str, str], **thumbnail_overrides: str) -> Path:
    entries = []
    for example_id, source in scripts.items():
        (directory / f"{example_id}.py").write_text(source, encoding="utf-8")
        entries.append(
            {
                "id": example_id,
                "title": example_id.replace("-", " ").title(),
                "file": f"{example_id}.py",
                "thumbnail": thumbnail_overrides.get(example_id, f"{example_id}.png"),
            }
        )
    (directory / "index.json").write_text(json.dumps({"examples": entries}), encoding="utf-8")
    return directory


def _solver(grid) -> FDTDSolver:
    solver = FDTDSolver(grid=grid)
    centre = tuple(extent / 2 for extent in grid.physical_extent())
    solver.add_source(GaussianPulse(position=centre, frequency=40e3, amplitude=100.0))
    return solver


@pytest.mark.parametrize(
    "example",
    json.loads((EXAMPLES_DIR / "index.json").read_text(encoding="utf-8"))["examples"],
    ids=lambda example: example["id"],
)
def test_gallery_thumbnail_is_a_small_400x300_png(example: dict) -> None:
    """Every gallery entry points at a committed thumbnail within the size budget."""
    expected = f"{example['id']}.png"
    assert example["thumbnail"] == expected
    path = EXAMPLES_DIR / expected
    assert path.is_file(), f"missing {expected}; run scripts/generate_example_thumbnails.py"
    assert _png_size(path) == (400, 300)
    assert path.stat().st_size < 100_000, f"{expected} is {path.stat().st_size} bytes"


def test_gallery_keeps_svg_placeholders_as_fallbacks() -> None:
    index = json.loads((EXAMPLES_DIR / "index.json").read_text(encoding="utf-8"))
    for example in index["examples"]:
        assert (EXAMPLES_DIR / f"{example['id']}.svg").is_file()


@pytest.mark.parametrize(
    ("plane", "expected_shape"),
    [("xz", (8, 12)), ("zx", (12, 8)), ("xy", (10, 12)), ("yz", (8, 10))],
)
def test_slice_recorder_lays_out_slice_horizontal_then_vertical(plane, expected_shape) -> None:
    gen = _load_generator()
    solver = _solver(UniformGrid(shape=(12, 10, 8), resolution=1e-3))
    recorder = gen.SliceRecorder(plane, None)
    original_step = FDTDSolver.step
    try:
        FDTDSolver.step = lambda self: (original_step(self), recorder.record(self))[0]
        solver.run(steps=3)
    finally:
        FDTDSolver.step = original_step

    run = recorder.primary()
    assert run.steps == 3
    assert [frame[2].shape for frame in run.frames] == [expected_shape] * 3
    assert [frame[1] for frame in run.frames] == [1, 2, 3]
    assert np.allclose([frame[0] for frame in run.frames], np.arange(1, 4) * solver.dt)
    slab = solver.p.take(run.slice_index, axis=recorder.normal_axis)
    assert np.array_equal(run.frames[2][2], slab.T if plane[0] < plane[1] else slab)


def test_slice_recorder_thins_long_runs_and_prefers_the_main_solver() -> None:
    gen = _load_generator()
    recorder = gen.SliceRecorder("xz", None, max_frames=4)
    for shape, steps in (((12, 10, 8), 40), ((6, 5, 4), 3)):
        solver = _solver(UniformGrid(shape=shape, resolution=1e-3))
        for _ in range(steps):
            solver.step()
            recorder.record(solver)

    main = recorder.primary()
    assert main.solver.shape == (12, 10, 8)
    assert 2 <= len(main.frames) < 8
    assert main.stride > 1
    recorded_steps = [frame[1] for frame in main.frames]
    assert recorded_steps == sorted(recorded_steps)
    assert recorded_steps[-1] <= 40
    with pytest.raises(gen.ThumbnailError):
        gen.SliceRecorder("xz", None).primary()


def test_slice_recorder_selects_a_run_by_stepping_order() -> None:
    gen = _load_generator()
    recorder = gen.SliceRecorder("xz", None)
    solvers = [_solver(UniformGrid(shape=(6, 5, 4), resolution=1e-3)) for _ in range(3)]
    for solver in solvers:
        solver.step()
        recorder.record(solver)

    assert recorder.primary().solver is solvers[0], "equal runs default to the first"
    assert recorder.primary(1).solver is solvers[1]
    assert recorder.primary(-1).solver is solvers[2]
    with pytest.raises(gen.ThumbnailError, match="stepped 3"):
        recorder.primary(3)


def test_slice_recorder_rejects_bad_plane() -> None:
    gen = _load_generator()
    with pytest.raises(ValueError):
        gen.SliceRecorder("xx", None)


def test_select_frame_by_time_or_energy() -> None:
    gen = _load_generator()
    frames = [
        (1.0e-6, 1, np.full((2, 2), 1.0)),
        (3.0e-6, 2, np.full((2, 2), 5.0)),
        (5.0e-6, 3, np.zeros((2, 2))),
    ]
    assert gen.select_frame(frames, 4.0e-6)[1] == 2
    assert gen.select_frame(frames, None)[1] == 2
    assert gen.select_frame(frames, 0.0)[1] == 1


def test_crop_frame_uses_physical_cell_edges() -> None:
    gen = _load_generator()
    coords = (np.array([0.5, 1.5, 4.0]), np.array([0.5, 1.5]), np.array([0.5, 1.5]))
    spacing = (np.array([1.0, 1.0, 4.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    run = gen.Run(solver=None, coords=coords, spacing=spacing, h_axis=0, v_axis=1, slice_index=0)
    frame = np.arange(6, dtype=np.float32).reshape(2, 3)

    field, h_edges, v_edges, uniform = gen.crop_frame(run, frame, None)
    assert field.shape == (2, 3)
    assert h_edges.tolist() == [0.0, 1.0, 2.0, 6.0]
    assert v_edges.tolist() == [0.0, 1.0, 2.0]
    assert uniform is False

    field, h_edges, v_edges, _ = gen.crop_frame(run, frame, (1.0, 6.0, 0.0, 2.0))
    assert field.tolist() == [[1.0, 2.0], [4.0, 5.0]]
    assert h_edges.tolist() == [1.0, 2.0, 6.0]
    assert v_edges.tolist() == [0.0, 1.0, 2.0]

    uniform_run = gen.Run(
        solver=None,
        coords=coords,
        spacing=(np.ones(3), np.ones(2), np.ones(2)),
        h_axis=1,
        v_axis=2,
        slice_index=0,
    )
    assert gen.crop_frame(uniform_run, frame, None)[3] is True
    with pytest.raises(gen.ThumbnailError):
        gen.crop_frame(run, frame, (10.0, 20.0, 0.0, 2.0))


def test_crop_frame_keeps_nonuniform_grid_in_physical_coordinates() -> None:
    gen = _load_generator()
    grid = NonuniformGrid.from_stretch(shape=(6, 5, 4), base_resolution=1e-3, stretch_z=1.1)
    solver = _solver(grid)
    solver.step()
    recorder = gen.SliceRecorder("zx", None)
    recorder.record(solver)
    run = recorder.primary()

    field, h_edges, v_edges, uniform = gen.crop_frame(run, run.frames[0][2], None)

    assert field.shape == (6, 4)
    assert uniform is False
    assert abs((h_edges[-1] - h_edges[0]) - grid.physical_extent()[2]) < 1e-12
    assert np.all(np.diff(h_edges) > 0)
    assert np.allclose(np.diff(v_edges), 1e-3)


def test_end_to_end_generates_thumbnail_from_a_gallery_entry(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    gen = _load_generator()
    gallery = _write_gallery(tmp_path, {"tiny-pulse": TINY_EXAMPLE})

    assert gen.main(["--examples-dir", str(gallery)]) == 0

    path = gallery / "tiny-pulse.png"
    assert _png_size(path) == (400, 300)
    assert path.stat().st_size < gen.MAX_PNG_BYTES
    assert not list(tmp_path.glob("*.h5")), "example output must stay in the scratch directory"
    assert FDTDSolver.step.__name__ == "step", "the capture hook must be removed after a run"


def test_failure_names_the_example_and_exits_non_zero(tmp_path: Path, capsys) -> None:
    pytest.importorskip("matplotlib")
    gen = _load_generator()
    gallery = _write_gallery(
        tmp_path,
        {
            "tiny-pulse": TINY_EXAMPLE,
            "broken": "raise RuntimeError('boom')\n",
            "legacy": TINY_EXAMPLE,
        },
        legacy="legacy.svg",
    )

    assert gen.main(["--examples-dir", str(gallery)]) == 1

    err = capsys.readouterr().err
    assert "broken.py raised RuntimeError: boom" in err
    assert "thumbnail must be 'legacy.png', found 'legacy.svg'" in err
    assert "thumbnail generation failed for: broken, legacy" in err
    assert (gallery / "tiny-pulse.png").is_file()
    assert not (gallery / "broken.png").exists()


def test_unknown_entry_id_is_reported(tmp_path: Path, capsys) -> None:
    gen = _load_generator()
    gallery = _write_gallery(tmp_path, {"tiny-pulse": TINY_EXAMPLE})

    assert gen.main(["--examples-dir", str(gallery), "--only", "nope"]) == 1
    assert "not in index.json: nope" in capsys.readouterr().err


def test_oversized_thumbnail_is_removed_and_reported(tmp_path: Path, capsys, monkeypatch) -> None:
    pytest.importorskip("matplotlib")
    gen = _load_generator()
    gallery = _write_gallery(tmp_path, {"tiny-pulse": TINY_EXAMPLE})
    monkeypatch.setattr(gen, "MAX_PNG_BYTES", 1000)

    assert gen.main(["--examples-dir", str(gallery)]) == 1
    assert "tiny-pulse.png is" in capsys.readouterr().err
    assert not (gallery / "tiny-pulse.png").exists()


@pytest.mark.parametrize("field", [np.zeros((4, 6)), np.ones((4, 6))], ids=["blank", "uniform"])
def test_render_thumbnail_rejects_featureless_field(tmp_path: Path, field) -> None:
    pytest.importorskip("matplotlib")
    gen = _load_generator()
    with pytest.raises(gen.ThumbnailError, match="blank|uniform"):
        gen.render_thumbnail(
            field,
            np.arange(7.0),
            np.arange(5.0),
            uniform=True,
            title="flat",
            time_s=1e-6,
            step=1,
            out_path=tmp_path / "flat.png",
        )


def test_render_thumbnail_writes_400x300_png(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    gen = _load_generator()
    rng = np.random.default_rng(0)
    field = rng.normal(size=(30, 40)).astype(np.float32)
    out = tmp_path / "noise.png"

    gen.render_thumbnail(
        field,
        np.arange(41.0),
        np.arange(31.0),
        uniform=True,
        title="Noise",
        time_s=2.5e-3,
        step=7,
        out_path=out,
    )

    assert _png_size(out) == (400, 300)
    assert out.stat().st_size < gen.MAX_PNG_BYTES
