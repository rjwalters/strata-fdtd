#!/usr/bin/env python3
"""Generate PNG thumbnails for the web examples gallery from real simulation runs.

Every entry in ``strata-web/public/examples/index.json`` is produced by executing
its script unmodified at the full grid size and duration.  A hook on
``FDTDSolver.step`` captures one 2-D slice of the pressure field while the script
runs, the frame named in ``THUMBNAIL_SPECS`` is rendered with matplotlib, and the
result is written as ``<id>.png`` next to the script.

Usage:
    python scripts/generate_example_thumbnails.py                 # every entry
    python scripts/generate_example_thumbnails.py --only acoustic-lens
    python scripts/generate_example_thumbnails.py --output-dir /tmp/thumbs

Requires ``strata_fdtd`` (installed, or picked up from ``src/``) and ``matplotlib``.
The command exits non-zero and names every example that failed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import runpy
import struct
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

EXAMPLES_DIR = PROJECT_ROOT / "strata-web" / "public" / "examples"

WIDTH_PX = 400
HEIGHT_PX = 300
DPI = 100
MAX_PNG_BYTES = 100_000
COLORMAP = "RdBu_r"
BACKGROUND = "white"
BAND = 0.12
PADDING = 0.025
MIN_PIXEL_STD = 5.0
AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


class ThumbnailError(RuntimeError):
    """An example could not be turned into a thumbnail."""

    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


@dataclass(frozen=True)
class ThumbnailSpec:
    """How to picture one example.

    Attributes:
        plane: In-plane axes as two letters, horizontal first (e.g. ``"xz"``).
        at: Position in metres along the normal axis (default: domain centre).
        time: Simulation time in seconds of the frame to show (default: the
            frame with the most energy in the slice).
        window: Optional crop ``(h_min, h_max, v_min, v_max)`` in metres.
        percentile: ``|p|`` percentile that maps to the ends of the colormap, for
            fields whose source region dwarfs the wavefronts (default 99).
        run: Which solver to picture, by the order in which the script first
            stepped it (``-1`` is the last).  Default: the one that advanced the
            most steps, which cannot tell apart the runs of a comparison or sweep.
        stretch: Fill the frame by scaling the two axes independently, for
            domains too thin to read at equal aspect (e.g. an impedance tube).
    """

    plane: str = "xz"
    at: float | None = None
    time: float | None = None
    window: tuple[float, float, float, float] | None = None
    percentile: float = 99.0
    run: int | None = None
    stretch: bool = False


THUMBNAIL_SPECS: dict[str, ThumbnailSpec] = {
    "basic-pulse": ThumbnailSpec(time=90e-6, window=(0.0, 0.100, 0.0125, 0.0875)),
    "pzt-transducer": ThumbnailSpec(time=28e-6, window=(0.0, 0.075, 0.010, 0.070)),
    "resonant-cavity": ThumbnailSpec(plane="zx"),
    "acoustic-lens": ThumbnailSpec(time=219e-6),
    "doppler-effect": ThumbnailSpec(time=1.5e-3, percentile=95),
    "interference": ThumbnailSpec(time=800e-6),
    "phased-array": ThumbnailSpec(time=42e-6, window=(0.0, 0.100, 0.010, 0.085)),
    "nonuniform-grid": ThumbnailSpec(
        plane="zx", time=60e-6, window=(0.159 - 0.0333, 0.159 + 0.0333, 0.0, 0.050)
    ),
    # Tallest screen (last run): the wave diffracting over its top edge
    "noise-barrier": ThumbnailSpec(run=-1, time=650e-6, percentile=97),
    "room-acoustics": ThumbnailSpec(time=9.3e-3),
    # Thickest layer (last run): the pulse meeting the sample at the far end of the tube
    "absorber-thickness-sweep": ThumbnailSpec(
        plane="zx", run=-1, time=1.5e-3, window=(0.20, 0.50, 0.0, 0.024), stretch=True
    ),
    # Centre A-line, depth to the right: the echo leaving the sphere
    "ultrasound-bscan": ThumbnailSpec(plane="zx", run=8, time=22e-6, percentile=96),
    # Run with the crystal (the first run is the empty reference)
    "sonic-crystal": ThumbnailSpec(plane="zx", run=-1, time=450e-6),
}


@dataclass
class Run:
    """Slice frames captured from one solver."""

    solver: object
    coords: tuple[np.ndarray, np.ndarray, np.ndarray]
    spacing: tuple[np.ndarray, np.ndarray, np.ndarray]
    h_axis: int
    v_axis: int
    slice_index: int
    steps: int = 0
    stride: int = 1
    frames: list[tuple[float, int, np.ndarray]] = field(default_factory=list)


class SliceRecorder:
    """Keep a bounded, roughly uniform sample of one 2-D slice of ``p`` across a run."""

    def __init__(self, plane: str, at: float | None, max_frames: int = 240) -> None:
        if len(plane) != 2 or plane[0] == plane[1] or any(c not in AXIS_INDEX for c in plane):
            raise ValueError(f"plane must be two different axes such as 'xz', got {plane!r}")
        self.h_axis = AXIS_INDEX[plane[0]]
        self.v_axis = AXIS_INDEX[plane[1]]
        self.normal_axis = 3 - self.h_axis - self.v_axis
        self.at = at
        self.max_frames = max_frames
        self.runs: dict[int, Run] = {}

    def record(self, solver) -> None:
        run = self.runs.get(id(solver))
        if run is None:
            run = self.runs[id(solver)] = self._start(solver)
        run.steps = solver.step_count
        if solver.step_count % run.stride:
            return
        slab = solver.p.take(run.slice_index, axis=self.normal_axis)
        if self.h_axis < self.v_axis:
            slab = slab.T
        run.frames.append((solver.time, solver.step_count, np.array(slab, dtype=np.float32)))
        if len(run.frames) >= self.max_frames:
            run.frames = run.frames[::2]
            run.stride *= 2

    def _start(self, solver) -> Run:
        grid = solver.grid
        coords = (grid.x_coords, grid.y_coords, grid.z_coords)
        spacing = (grid.dx, grid.dy, grid.dz)
        along = coords[self.normal_axis]
        at = self.at if self.at is not None else grid.physical_extent()[self.normal_axis] / 2
        slice_index = int(np.argmin(np.abs(along - at)))
        return Run(
            solver=solver,
            coords=coords,
            spacing=spacing,
            h_axis=self.h_axis,
            v_axis=self.v_axis,
            slice_index=slice_index,
        )

    def primary(self, index: int | None = None) -> Run:
        """Run number ``index``, or the one that advanced the most steps."""
        if not self.runs:
            raise ThumbnailError("the script never stepped a solver")
        if index is not None:
            runs = list(self.runs.values())
            if not -len(runs) <= index < len(runs):
                raise ThumbnailError(f"run {index} requested, the script stepped {len(runs)}")
            return runs[index]
        return max(self.runs.values(), key=lambda r: (r.steps, r.solver.p.size))


def run_example_script(script: Path, recorder: SliceRecorder) -> str:
    """Execute one example script in a scratch directory, capturing ``recorder`` frames.

    Returns the script's captured output.
    """
    from strata_fdtd import FDTDSolver

    original_step = FDTDSolver.step
    original_argv = sys.argv
    original_cwd = Path.cwd()
    log = io.StringIO()

    def capturing_step(self):
        original_step(self)
        recorder.record(self)

    FDTDSolver.step = capturing_step
    try:
        with tempfile.TemporaryDirectory(prefix="thumbnail-") as scratch:
            os.chdir(scratch)
            sys.argv = [str(script)]
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                runpy.run_path(str(script), run_name="__main__")
    except Exception as exc:
        raise ThumbnailError(
            f"{script.name} raised {type(exc).__name__}: {exc}", log.getvalue()
        ) from exc
    finally:
        sys.argv = original_argv
        os.chdir(original_cwd)
        FDTDSolver.step = original_step
    return log.getvalue()


def select_frame(
    frames: list[tuple[float, int, np.ndarray]], time: float | None
) -> tuple[float, int, np.ndarray]:
    """Pick the frame closest to ``time``, or the most energetic one when ``time`` is None."""
    if time is None:
        return max(frames, key=lambda f: float(np.mean(np.square(f[2], dtype=np.float64))))
    return min(frames, key=lambda f: abs(f[0] - time))


def cell_edges(coords: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    return np.concatenate([coords - spacing / 2, [coords[-1] + spacing[-1] / 2]])


def window_bounds(edges: np.ndarray, low: float, high: float) -> tuple[int, int]:
    """Edge indices of the cells inside ``[low, high]``, clipped to the axis."""
    first = max(int(np.searchsorted(edges, low, side="right")) - 1, 0)
    last = min(int(np.searchsorted(edges, high, side="left")), len(edges) - 1)
    return first, last


def crop_frame(
    run: Run, frame: np.ndarray, window: tuple[float, float, float, float] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(field[v, h], h_edges, v_edges, uniform_axes)`` in metres."""
    h_spacing, v_spacing = run.spacing[run.h_axis], run.spacing[run.v_axis]
    h_edges = cell_edges(run.coords[run.h_axis], h_spacing)
    v_edges = cell_edges(run.coords[run.v_axis], v_spacing)
    if window is not None:
        h0, h1 = window_bounds(h_edges, window[0], window[1])
        v0, v1 = window_bounds(v_edges, window[2], window[3])
        frame = frame[v0:v1, h0:h1]
        h_edges = h_edges[h0 : h1 + 1]
        v_edges = v_edges[v0 : v1 + 1]
    if frame.size == 0:
        raise ThumbnailError("the window selects no cells")
    uniform = all(np.ptp(s) <= 1e-9 * float(np.mean(s)) for s in (h_spacing, v_spacing))
    return frame, h_edges, v_edges, uniform


def format_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    return f"{seconds * 1e3:.2f} ms"


def render_thumbnail(
    field: np.ndarray,
    h_edges: np.ndarray,
    v_edges: np.ndarray,
    *,
    uniform: bool,
    title: str,
    time_s: float,
    step: int,
    out_path: Path,
    percentile: float = 99.0,
    stretch: bool = False,
) -> None:
    """Draw the slice in physical coordinates with a title band and save a 400x300 PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    limit = float(np.percentile(np.abs(field), percentile))
    if limit <= 0:
        raise ThumbnailError("the pressure slice is blank")
    extent = (float(h_edges[0]), float(h_edges[-1]), float(v_edges[0]), float(v_edges[-1]))
    fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI, facecolor=BACKGROUND)
    try:
        ax = fig.add_axes([0, 0, 1, 1], facecolor=BACKGROUND)
        ax.set_axis_off()
        if uniform:
            ax.imshow(
                field,
                origin="lower",
                extent=extent,
                cmap=COLORMAP,
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
        else:
            ax.pcolormesh(
                h_edges, v_edges, field, shading="flat", cmap=COLORMAP, vmin=-limit, vmax=limit
            )
        ax.set_xlim(*extent[:2])
        ax.set_ylim(*extent[2:])
        if stretch:
            ax.set_aspect("auto")
        else:
            ax.set_aspect("equal", adjustable="box", anchor="C")

        fig.add_artist(
            Rectangle(
                (0, 1 - BAND), 1, BAND, transform=fig.transFigure, facecolor="black", alpha=0.65
            )
        )
        heading = fig.text(
            PADDING,
            1 - BAND / 2,
            title,
            ha="left",
            va="center",
            color="white",
            fontsize=11,
            fontweight="bold",
        )
        stamp = fig.text(
            1 - PADDING,
            1 - BAND / 2,
            f"t = {format_time(time_s)} · step {step}",
            ha="right",
            va="center",
            color="#f0f0f0",
            fontsize=9,
        )
        _fit_title(fig, heading, stamp)
        fig.savefig(out_path, dpi=DPI, facecolor=BACKGROUND, metadata={"Software": None})
        fig.canvas.draw()
        rgb = _field_pixels(fig, ax)
    finally:
        plt.close(fig)
    if rgb.size == 0 or float(rgb.std(axis=(0, 1)).max()) < MIN_PIXEL_STD:
        raise ThumbnailError("the rendered thumbnail is blank or uniform")


def _fit_title(fig, heading, stamp) -> None:
    """Shrink a long title until it clears the time stamp on the right."""
    renderer = fig.canvas.get_renderer()
    limit = stamp.get_window_extent(renderer).x0 - PADDING * WIDTH_PX
    while heading.get_window_extent(renderer).x1 > limit and heading.get_fontsize() > 7:
        heading.set_fontsize(heading.get_fontsize() - 0.5)


def _field_pixels(fig, ax) -> np.ndarray:
    """RGB pixels of the drawn slice below the title band."""
    ax.apply_aspect()
    box = ax.get_window_extent()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    top = max(int(HEIGHT_PX - box.y1), int(BAND * HEIGHT_PX))
    bottom = int(HEIGHT_PX - box.y0)
    return rgba[top:bottom, int(box.x0) : int(box.x1), :3].astype(np.float64)


def read_png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ThumbnailError(f"{path.name} is not a PNG")
    return struct.unpack(">II", header[16:24])


def generate_thumbnail(
    example: dict, spec: ThumbnailSpec, examples_dir: Path, output_dir: Path
) -> dict:
    """Run one gallery entry and write ``<id>.png``; return a small summary."""
    example_id = example["id"]
    script = examples_dir / example["file"]
    if not script.is_file():
        raise ThumbnailError(f"script not found: {script}")

    recorder = SliceRecorder(spec.plane, spec.at)
    log = run_example_script(script, recorder)
    run = recorder.primary(spec.run)
    if not run.frames:
        raise ThumbnailError("no frames were captured", log)

    time_s, step, frame = select_frame(run.frames, spec.time)
    field, h_edges, v_edges, uniform = crop_frame(run, frame, spec.window)
    out_path = output_dir / f"{example_id}.png"
    try:
        render_thumbnail(
            field,
            h_edges,
            v_edges,
            uniform=uniform,
            title=example["title"],
            time_s=time_s,
            step=step,
            out_path=out_path,
            percentile=spec.percentile,
            stretch=spec.stretch,
        )
        width, height = read_png_size(out_path)
        size = out_path.stat().st_size
        if (width, height) != (WIDTH_PX, HEIGHT_PX):
            raise ThumbnailError(
                f"{out_path.name} is {width}x{height} px, expected {WIDTH_PX}x{HEIGHT_PX}"
            )
        if size >= MAX_PNG_BYTES:
            raise ThumbnailError(
                f"{out_path.name} is {size / 1000:.1f} KB, limit is {MAX_PNG_BYTES / 1000:.0f} KB"
            )
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise ThumbnailError(str(exc), log) from exc
    return {
        "time": time_s,
        "step": step,
        "path": out_path,
        "size": size,
        "native": bool(getattr(run.solver, "using_native", False)),
    }


def load_examples(examples_dir: Path, only: list[str] | None) -> list[dict]:
    examples = json.loads((examples_dir / "index.json").read_text(encoding="utf-8"))["examples"]
    if not only:
        return examples
    by_id = {example["id"]: example for example in examples}
    missing = [example_id for example_id in only if example_id not in by_id]
    if missing:
        raise ThumbnailError(f"not in index.json: {', '.join(missing)}")
    return [by_id[example_id] for example_id in only]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--only", action="append", metavar="ID", help="generate just this entry (repeatable)"
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=EXAMPLES_DIR,
        help="directory holding index.json and the scripts",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="where to write the PNGs (default: the examples directory)"
    )
    args = parser.parse_args(argv)

    examples_dir = args.examples_dir
    output_dir = args.output_dir or examples_dir
    try:
        examples = load_examples(examples_dir, args.only)
    except (OSError, ValueError, KeyError, ThumbnailError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for number, example in enumerate(examples, 1):
        example_id = example["id"]
        expected = f"{example_id}.png"
        print(f"[{number}/{len(examples)}] {example_id}: running {example['file']}", flush=True)
        if example.get("thumbnail") != expected:
            failures.append(example_id)
            print(
                f"  FAILED: {example_id}: thumbnail must be {expected!r}, found {example.get('thumbnail')!r}",
                file=sys.stderr,
            )
            continue
        try:
            info = generate_thumbnail(
                example, THUMBNAIL_SPECS.get(example_id, ThumbnailSpec()), examples_dir, output_dir
            )
        except Exception as exc:
            failures.append(example_id)
            label = exc if isinstance(exc, ThumbnailError) else f"{type(exc).__name__}: {exc}"
            print(f"  FAILED: {example_id}: {label}", file=sys.stderr)
            details = getattr(exc, "details", "")
            if details:
                print(details, file=sys.stderr)
            if not isinstance(exc, ThumbnailError):
                traceback.print_exc()
            continue
        print(
            f"  frame t = {format_time(info['time'])} (step {info['step']}, "
            f"{'native' if info['native'] else 'python'} backend) -> {info['path']} ({info['size'] / 1000:.1f} KB)",
            flush=True,
        )

    if failures:
        print(f"thumbnail generation failed for: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
