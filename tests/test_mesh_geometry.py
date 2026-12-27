"""Tests for watertight triangle-mesh / STL voxelization and GPU backend parity."""

from __future__ import annotations

import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from strata_fdtd import (
    PML,
    Box,
    FDTDSolver,
    GaussianPulse,
    TriangleMesh,
    UniformGrid,
    voxelize_solids,
)


def _cube_mesh(
    min_corner: tuple[float, float, float],
    max_corner: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 12-triangle axis-aligned box with outward right-hand normals."""
    x0, y0, z0 = min_corner
    x1, y1, z1 = max_corner
    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z bottom
            [4, 5, 6],
            [4, 6, 7],  # +Z top
            [0, 1, 5],
            [0, 5, 4],  # -Y front
            [2, 3, 7],
            [2, 7, 6],  # +Y back
            [0, 4, 7],
            [0, 7, 3],  # -X left
            [1, 2, 6],
            [1, 6, 5],  # +X right
        ],
        dtype=np.int32,
    )
    return verts, tris


def _write_binary_stl(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=[("f", "<f4", 12), ("x", "<u2")])
    rec["f"] = np.hstack([n, a, b, c])
    path.write_bytes(b"strata test stl".ljust(80, b"\0") + struct.pack("<I", len(tris)) + rec.tobytes())


def _write_ascii_stl(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = ["solid test"]
    for t in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for idx in t:
            x, y, z = verts[idx]
            lines.append(f"      vertex {x:.8f} {y:.8f} {z:.8f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test")
    path.write_text("\n".join(lines))


def test_triangle_mesh_matches_analytic_box_voxelization() -> None:
    grid = UniformGrid(shape=(24, 24, 24), resolution=1e-3)
    analytic = Box(center=(0.012, 0.012, 0.012), size=(0.010, 0.008, 0.012))
    verts, tris = _cube_mesh((0.007, 0.008, 0.006), (0.017, 0.016, 0.018))
    mesh = TriangleMesh(verts, tris)

    mask_mesh = mesh.voxelize(grid)
    mask_box = analytic.voxelize(grid)
    assert np.array_equal(mask_mesh, mask_box)

    # SDF sign and distance check
    pts = np.array(
        [
            [0.012, 0.012, 0.012],  # center (inside: -0.004 m to y face)
            [0.020, 0.012, 0.012],  # outside (+0.003 m from +x face)
        ]
    )
    d = mesh.sdf(pts)
    assert d[0] == pytest.approx(-0.004, abs=1e-6)
    assert d[1] == pytest.approx(0.003, abs=1e-6)


def test_binary_and_ascii_stl_loading_and_voxelize_solids(tmp_path: Path) -> None:
    # Build a millimeter-unit STL cube (10..20 mm) and voxelize at scale=1e-3 m/mm
    verts_mm, tris = _cube_mesh((10.0, 10.0, 8.0), (20.0, 18.0, 16.0))
    bin_stl = tmp_path / "part_bin.stl"
    asc_stl = tmp_path / "part_asc.stl"
    _write_binary_stl(bin_stl, verts_mm, tris)
    _write_ascii_stl(asc_stl, verts_mm, tris)

    grid = UniformGrid(shape=(30, 30, 24), resolution=1e-3)
    m_bin = TriangleMesh.from_stl(bin_stl, scale=1e-3, is_solid=True)
    m_asc = TriangleMesh.from_stl(asc_stl, scale=1e-3, is_solid=True)

    air_bin = m_bin.voxelize(grid)
    air_asc = m_asc.voxelize(grid)
    air_multi = voxelize_solids(grid, [bin_stl], scale=1e-3)

    assert np.array_equal(air_bin, air_asc)
    assert np.array_equal(air_bin, air_multi)
    assert not air_bin[15, 14, 12]  # inside solid block -> False
    assert air_bin[3, 3, 3]  # outside in free air -> True

    # Verify FDTDSolver accepts TriangleMesh directly via set_geometry()
    solver = FDTDSolver(grid=grid, backend="native")
    solver.set_geometry(m_bin)
    solver.add_boundary(PML(depth=4))
    solver.add_source(GaussianPulse(position=(5, 14, 12), frequency=4000.0))
    solver.add_probe("behind_block", position=(24, 14, 12))
    solver.run(steps=40)
    assert np.all(solver.p[~air_bin] == 0.0)


@pytest.mark.skipif(
    not __import__("strata_fdtd.core.solver", fromlist=["has_gpu_backend"]).has_gpu_backend(),
    reason="PyTorch MPS/CUDA GPU backend not installed",
)
def test_gpu_backend_matches_python_with_geometry_and_pml() -> None:
    shape = (24, 24, 24)
    dx = 2e-3
    mask = np.ones(shape, dtype=bool)
    mask[12:15, 8:16, 8:16] = False  # rigid baffle inside domain

    solvers = {}
    for backend in ("python", "gpu"):
        s = FDTDSolver(shape=shape, resolution=dx, backend=backend)
        s.set_geometry(mask)
        s.add_boundary(PML(depth=4))
        s.add_source(GaussianPulse(position=(7, 12, 12), frequency=2500.0))
        s.add_probe("front", position=(10, 12, 12))
        s.add_probe("rear", position=(18, 12, 12))
        s.run(steps=45)
        solvers[backend] = s

    np.testing.assert_allclose(
        solvers["gpu"].get_probe_data()["front"],
        solvers["python"].get_probe_data()["front"],
        rtol=1e-4,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        solvers["gpu"].get_probe_data()["rear"],
        solvers["python"].get_probe_data()["rear"],
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.all(solvers["gpu"].p[~mask] == 0.0)


def test_open_mesh_warns_and_watertight_mesh_does_not():
    verts, tris = _cube_mesh((0.0, 0.0, 0.0), (0.01, 0.01, 0.01))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TriangleMesh(verts, tris)
    with pytest.warns(UserWarning, match="3 edges"):
        TriangleMesh(verts, tris[:-1])
    flipped = tris.copy()
    flipped[0] = flipped[0][::-1]
    with pytest.warns(UserWarning, match="not watertight"):
        TriangleMesh(verts, flipped)


def test_non_finite_vertex_is_rejected():
    verts, tris = _cube_mesh((0.0, 0.0, 0.0), (0.01, 0.01, 0.01))
    verts[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        TriangleMesh(verts, tris)


def test_contains_many_points_matches_the_box():
    mesh = TriangleMesh(*_cube_mesh((0.0, 0.0, 0.0), (0.01, 0.01, 0.01)))
    pts = np.random.default_rng(0).uniform(-0.005, 0.015, (5001, 3))
    np.testing.assert_array_equal(mesh.contains(pts), np.all((pts > 0) & (pts < 0.01), axis=1))


def test_run_rejects_duration_with_steps():
    solver = FDTDSolver(shape=(8, 8, 8), resolution=1e-3)
    with pytest.raises(ValueError, match="not both"):
        solver.run(duration=1e-5, steps=7)
