"""Web gallery examples: ``strata-web/public/examples/index.json`` and its scripts.

Every entry in the gallery index must point at an existing script and thumbnail,
and every listed script must run against the current ``strata_fdtd`` API. The
scripts are executed with the step count capped so that the whole gallery fits
in the time budget of a CI run; the full-size runs are reported in the PR that
added each example.
"""

from __future__ import annotations

import json
import runpy
import warnings
from pathlib import Path
from xml.etree import ElementTree

import pytest

from strata_fdtd import FDTDSolver
from strata_fdtd.io import HDF5ResultReader

REPO_ROOT = Path(__file__).resolve().parents[1]
GALLERY_DIR = REPO_ROOT / "strata-web" / "public" / "examples"
INDEX_PATH = GALLERY_DIR / "index.json"

REQUIRED_FIELDS = (
    "id",
    "title",
    "description",
    "file",
    "thumbnail",
    "category",
    "difficulty",
    "tags",
    "estimatedRuntime",
    "estimatedSize",
    "gridSize",
    "features",
)
DIFFICULTIES = {"Beginner", "Intermediate", "Advanced"}
MAX_SMOKE_STEPS = 12


def _load_index() -> dict:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


EXAMPLES = _load_index()["examples"]
EXAMPLE_IDS = [example["id"] for example in EXAMPLES]


def test_gallery_index_is_consistent() -> None:
    ids = [example["id"] for example in EXAMPLES]
    assert len(EXAMPLES) >= 13
    assert len(set(ids)) == len(ids), "gallery ids must be unique"
    assert len({example["category"] for example in EXAMPLES}) >= 3
    for example in EXAMPLES:
        for field in REQUIRED_FIELDS:
            assert field in example, f"{example['id']}: missing field {field!r}"
        assert example["difficulty"] in DIFFICULTIES, example["id"]
        assert (GALLERY_DIR / example["file"]).is_file(), example["id"]
        assert (GALLERY_DIR / example["thumbnail"]).is_file(), example["id"]


def test_gallery_thumbnails_are_svg() -> None:
    for example in EXAMPLES:
        root = ElementTree.parse(GALLERY_DIR / example["thumbnail"]).getroot()
        assert root.tag.endswith("svg"), example["id"]


@pytest.mark.parametrize("example", EXAMPLES, ids=EXAMPLE_IDS)
def test_gallery_script_runs(
    example: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute a gallery script end-to-end with capped timesteps in a temp dir."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)

    orig_run = FDTDSolver.run
    orig_step = FDTDSolver.step

    def _fast_run(self: FDTDSolver, *args, **kwargs):
        if kwargs.get("track_energy"):
            kwargs["energy_sample_interval"] = 1
        if args and args[0] is not None:
            args = (min(args[0], MAX_SMOKE_STEPS * self.dt), *args[1:])
        if kwargs.get("duration") is not None:
            kwargs["duration"] = min(kwargs["duration"], MAX_SMOKE_STEPS * self.dt)
        if kwargs.get("steps") is not None:
            kwargs["steps"] = min(kwargs["steps"], MAX_SMOKE_STEPS)
        return orig_run(self, *args, **kwargs)

    def _capped_step(self: FDTDSolver) -> None:
        if self._step_count < MAX_SMOKE_STEPS:
            orig_step(self)

    monkeypatch.setattr(FDTDSolver, "run", _fast_run)
    monkeypatch.setattr(FDTDSolver, "step", _capped_step)

    script = GALLERY_DIR / example["file"]
    # A capped run leaves probes empty or tiny; the analysis sections then divide by
    # zero spectra, which is a property of the cap and not of the script
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_path(str(script), run_name="__main__")

    for h5_file in tmp_path.glob("*.h5"):
        with HDF5ResultReader(h5_file) as reader:
            assert "grid" in reader.get_metadata()
