"""Watertight triangle-mesh geometry & fast scanline-winding voxelizer for Strata FDTD.

Bridges CAD assemblies (binary/ASCII STL files and ``manifold3d.Manifold`` CSG objects)
directly into ``FDTDSolver`` / ``GPUFDTDSolver`` grids without external mesh dependencies.

Conventions:
- As an ``SDFPrimitive``, ``TriangleMesh.sdf(points)`` is negative inside the mesh and
  positive outside, and ``TriangleMesh.voxelize(grid)`` returns ``True`` inside the mesh
  (matching ``Box`` / ``Sphere`` / ``Cylinder`` cavity convention) unless ``is_solid=True``
  is set, in which case ``voxelize(grid)`` returns an FDTD air mask (``True`` = air outside
  the solid part, ``False`` = rigid solid inside the mesh).
- For open-air multi-part CAD assemblies (e.g., an enclosure + heatsink + PCB in free air),
  use :func:`voxelize_solids` to carve one or more solid meshes out of an air grid in a
  single pass.
"""

from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from strata_fdtd.geometry.sdf import SDFPrimitive

if TYPE_CHECKING:
    from strata_fdtd.core.grid import NonuniformGrid, UniformGrid


def _parse_stl_bytes(data: bytes) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Parse binary or ASCII STL bytes into deduplicated ``(vertices, triangles)``."""
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        expected_len = 84 + 50 * tri_count
        if expected_len == len(data) and tri_count > 0:
            dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("verts", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            recs = np.frombuffer(data, dtype=dtype, offset=84, count=tri_count)
            raw_verts = recs["verts"].reshape(-1, 3).astype(np.float64)
            verts, inverse = np.unique(raw_verts, axis=0, return_inverse=True)
            tris = inverse.reshape(-1, 3).astype(np.int32)
            return verts, tris

    # Fallback: ASCII STL parser
    text = data.decode("utf-8", errors="ignore")
    coords: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not coords or len(coords) % 3 != 0:
        raise ValueError("Invalid or empty STL data")
    raw_verts = np.asarray(coords, dtype=np.float64)
    verts, inverse = np.unique(raw_verts, axis=0, return_inverse=True)
    tris = inverse.reshape(-1, 3).astype(np.int32)
    return verts, tris


def _count_open_edges(tris: NDArray[np.integer], n_verts: int) -> int:
    """Edges not matched by the same edge in the opposite direction (0 if watertight)."""
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    edges = edges[edges[:, 0] != edges[:, 1]]  # degenerate triangles
    lo, hi = edges.min(axis=1), edges.max(axis=1)
    _, edge = np.unique(lo * n_verts + hi, return_inverse=True)
    balance = np.bincount(edge.ravel(), weights=np.where(edges[:, 0] == lo, 1, -1))
    return int(np.count_nonzero(balance))


def _closest_point_on_triangles_sq(
    points: NDArray[np.float64],
    v0: NDArray[np.float64],
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Squared Euclidean distance from each point in ``points`` (P, 3) to the nearest triangle (T, 3)."""
    ab = v1 - v0  # (T, 3)
    ac = v2 - v0  # (T, 3)
    min_d2 = np.full(len(points), np.inf, dtype=np.float64)

    # Chunk over triangles to keep memory bounded
    t_chunk = 256
    for t0 in range(0, len(v0), t_chunk):
        t1 = min(len(v0), t0 + t_chunk)
        a = v0[t0:t1][None, :, :]  # (1, C, 3)
        b = v1[t0:t1][None, :, :]
        c = v2[t0:t1][None, :, :]
        e_ab = ab[t0:t1][None, :, :]
        e_ac = ac[t0:t1][None, :, :]
        p = points[:, None, :]  # (P, 1, 3)

        ap = p - a
        d1 = np.sum(e_ab * ap, axis=-1)
        d2 = np.sum(e_ac * ap, axis=-1)

        bp = p - b
        d3 = np.sum(e_ab * bp, axis=-1)
        d4 = np.sum(e_ac * bp, axis=-1)

        cp = p - c
        d5 = np.sum(e_ab * cp, axis=-1)
        d6 = np.sum(e_ac * cp, axis=-1)

        # Default: face interior projection
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        denom = 1.0 / np.maximum(va + vb + vc, 1e-30)
        v_face = vb * denom
        w_face = vc * denom
        closest = a + e_ab * v_face[..., None] + e_ac * w_face[..., None]

        # Edge BC
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        w_bc = np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30), 0.0, 1.0)
        closest = np.where(m_bc[..., None], b + w_bc[..., None] * (c - b), closest)

        # Edge AC
        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        w_ac = np.clip(d2 / np.maximum(d2 - d6, 1e-30), 0.0, 1.0)
        closest = np.where(m_ac[..., None], a + w_ac[..., None] * e_ac, closest)

        # Edge AB
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        v_ab = np.clip(d1 / np.maximum(d1 - d3, 1e-30), 0.0, 1.0)
        closest = np.where(m_ab[..., None], a + v_ab[..., None] * e_ab, closest)

        # Vertex C, B, A regions
        m_c = (d6 >= 0.0) & (d5 <= d6)
        closest = np.where(m_c[..., None], c, closest)
        m_b = (d3 >= 0.0) & (d4 <= d3)
        closest = np.where(m_b[..., None], b, closest)
        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        closest = np.where(m_a[..., None], a, closest)

        d2_batch = np.sum((p - closest) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, np.min(d2_batch, axis=1))

    return min_d2


class TriangleMesh(SDFPrimitive):
    """Watertight triangle mesh primitive with O(surface-area) scanline-winding voxelization.

    Args:
        vertices: ``(V, 3)`` vertex coordinates in meters (after ``scale`` is applied).
        triangles: ``(T, 3)`` integer triangle vertex indices.
        scale: Coordinate multiplier applied to ``vertices`` (e.g. ``1e-3`` for mm CAD STLs).
        is_solid: When ``False`` (default, matching ``SDFPrimitive``), ``voxelize(grid)``
            returns ``True`` inside the mesh. When ``True``, ``voxelize(grid)`` returns an
            FDTD air mask where ``False`` marks the solid interior of the part and ``True``
            marks air outside.
    """

    def __init__(
        self,
        vertices: NDArray[np.floating],
        triangles: NDArray[np.integer],
        *,
        scale: float = 1.0,
        is_solid: bool = False,
    ) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(triangles, dtype=np.int32)
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
            raise ValueError(f"vertices must have shape (V, 3) with V >= 3, got {verts.shape}")
        if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) < 1:
            raise ValueError(f"triangles must have shape (T, 3) with T >= 1, got {tris.shape}")
        if np.any(tris < 0) or np.any(tris >= len(verts)):
            raise ValueError("Triangle vertex indices out of range")
        if not np.all(np.isfinite(verts)):
            raise ValueError("Mesh has non-finite vertex coordinates")
        n_open = _count_open_edges(tris, len(verts))
        if n_open:
            warnings.warn(
                f"Mesh is not watertight: {n_open} edges are not shared by two consistently "
                "oriented triangles, so inside and outside may be wrong. Repair the mesh.",
                stacklevel=2,
            )

        self.vertices = verts * float(scale)
        self.triangles = tris
        self.is_solid = bool(is_solid)

        self._v0 = self.vertices[self.triangles[:, 0]]
        self._v1 = self.vertices[self.triangles[:, 1]]
        self._v2 = self.vertices[self.triangles[:, 2]]
        self._bbox_min = self.vertices.min(axis=0)
        self._bbox_max = self.vertices.max(axis=0)

    @classmethod
    def from_stl(
        cls,
        path: str | Path,
        *,
        scale: float = 1.0,
        is_solid: bool = False,
    ) -> TriangleMesh:
        """Load a binary or ASCII STL file into a :class:`TriangleMesh`."""
        data = Path(path).read_bytes()
        verts, tris = _parse_stl_bytes(data)
        return cls(verts, tris, scale=scale, is_solid=is_solid)

    @classmethod
    def from_manifold(
        cls,
        manifold_obj: Any,
        *,
        scale: float = 1.0,
        is_solid: bool = False,
    ) -> TriangleMesh:
        """Convert a ``manifold3d.Manifold`` (or ``manifold3d.Mesh``) directly into a :class:`TriangleMesh`."""
        mesh = manifold_obj.to_mesh() if hasattr(manifold_obj, "to_mesh") else manifold_obj
        verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
        tris = np.asarray(mesh.tri_verts, dtype=np.int32)
        return cls(verts, tris, scale=scale, is_solid=is_solid)

    @property
    def bounding_box(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        return self._bbox_min.copy(), self._bbox_max.copy()

    def contains_grid(self, grid: UniformGrid | NonuniformGrid) -> NDArray[np.bool_]:
        """Return 3D boolean mask where ``True`` marks grid cell centers inside the mesh.

        Uses +Z scanline winding numbers with Simulation-of-Simplicity irrational XY ray
        perturbation so shared triangle edges/vertices never double-count.
        """
        xs = np.asarray(grid.x_coords, dtype=np.float64)
        ys = np.asarray(grid.y_coords, dtype=np.float64)
        zs = np.asarray(grid.z_coords, dtype=np.float64)
        nx, ny, nz = len(xs), len(ys), len(zs)

        # Quick AABB reject if mesh misses the grid entirely
        if (
            self._bbox_max[0] < xs[0]
            or self._bbox_min[0] > xs[-1]
            or self._bbox_max[1] < ys[0]
            or self._bbox_min[1] > ys[-1]
            or self._bbox_max[2] < zs[0]
        ):
            return np.zeros((nx, ny, nz), dtype=bool)

        span = max(float(np.max(self._bbox_max - self._bbox_min)), 1e-9)
        qx = xs + math.pi * 1e-9 * span
        qy = ys + math.sqrt(2.0) * 1e-9 * span

        v0, v1, v2 = self._v0, self._v1, self._v2
        e1x = v1[:, 0] - v0[:, 0]
        e1y = v1[:, 1] - v0[:, 1]
        e2x = v2[:, 0] - v0[:, 0]
        e2y = v2[:, 1] - v0[:, 1]
        det = e1x * e2y - e1y * e2x  # == n_z

        valid = np.abs(det) > 1e-18 * (span * span)
        tri_min_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
        tri_max_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
        tri_min_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
        tri_max_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

        i0_all = np.searchsorted(qx, tri_min_x, side="left")
        i1_all = np.searchsorted(qx, tri_max_x, side="right")
        j0_all = np.searchsorted(qy, tri_min_y, side="left")
        j1_all = np.searchsorted(qy, tri_max_y, side="right")

        active = np.flatnonzero(valid & (i0_all < i1_all) & (j0_all < j1_all))
        diff = np.zeros((nx, ny, nz + 1), dtype=np.int16)

        for t in active:
            i0, i1 = int(i0_all[t]), int(i1_all[t])
            j0, j1 = int(j0_all[t]), int(j1_all[t])
            inv_det = 1.0 / float(det[t])
            # Bottom face (n_z < 0): entering solid going +Z -> +1; top face (n_z > 0): exiting -> -1
            step = 1 if det[t] < 0.0 else -1

            dx = qx[i0:i1, None] - v0[t, 0]  # (ni, 1)
            dy = qy[None, j0:j1] - v0[t, 1]  # (1, nj)
            u = (dx * e2y[t] - dy * e2x[t]) * inv_det
            v = (e1x[t] * dy - e1y[t] * dx) * inv_det
            hit = (u > 0.0) & (v > 0.0) & ((u + v) < 1.0)
            if not np.any(hit):
                continue

            hi, hj = np.nonzero(hit)
            u_hit = u[hi, hj]
            v_hit = v[hi, hj]
            z_hit = (1.0 - u_hit - v_hit) * v0[t, 2] + u_hit * v1[t, 2] + v_hit * v2[t, 2]
            kz = np.searchsorted(zs, z_hit, side="left")
            np.add.at(diff, (i0 + hi, j0 + hj, kz), step)

        winding = np.cumsum(diff[:, :, :nz], axis=2)
        return winding != 0

    def contains(self, points: NDArray[np.floating]) -> NDArray[np.bool_]:
        """Exact generalized +Z ray-winding containment test for arbitrary ``(N, 3)`` points."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {pts.shape}")

        # Bound memory, which grows with points times triangles
        p_chunk = 2048
        if len(pts) > p_chunk:
            return np.concatenate(
                [self.contains(pts[p : p + p_chunk]) for p in range(0, len(pts), p_chunk)]
            )

        in_aabb = np.all((pts >= self._bbox_min) & (pts <= self._bbox_max), axis=1)
        inside = np.zeros(len(pts), dtype=bool)
        cand_idx = np.flatnonzero(in_aabb)
        if len(cand_idx) == 0:
            return inside

        span = max(float(np.max(self._bbox_max - self._bbox_min)), 1e-9)
        cpts = pts[cand_idx].copy()
        cpts[:, 0] += math.pi * 1e-9 * span
        cpts[:, 1] += math.sqrt(2.0) * 1e-9 * span

        v0, v1, v2 = self._v0, self._v1, self._v2
        e1x = v1[:, 0] - v0[:, 0]
        e1y = v1[:, 1] - v0[:, 1]
        e2x = v2[:, 0] - v0[:, 0]
        e2y = v2[:, 1] - v0[:, 1]
        det = e1x * e2y - e1y * e2x
        valid = np.flatnonzero(np.abs(det) > 1e-18 * (span * span))

        winding = np.zeros(len(cpts), dtype=np.int32)
        t_chunk = 512
        for s in range(0, len(valid), t_chunk):
            ti = valid[s : s + t_chunk]
            inv_det = 1.0 / det[ti][None, :]  # (1, C)
            dx = cpts[:, 0:1] - v0[ti, 0][None, :]  # (P, C)
            dy = cpts[:, 1:2] - v0[ti, 1][None, :]
            u = (dx * e2y[ti][None, :] - dy * e2x[ti][None, :]) * inv_det
            v = (e1x[ti][None, :] * dy - e1y[ti][None, :] * dx) * inv_det
            hit = (u > 0.0) & (v > 0.0) & ((u + v) < 1.0)
            if not np.any(hit):
                continue
            z_hit = (
                (1.0 - u - v) * v0[ti, 2][None, :]
                + u * v1[ti, 2][None, :]
                + v * v2[ti, 2][None, :]
            )
            above = hit & (z_hit > cpts[:, 2:3])
            # Exiting upward (+Z, det > 0) above point contributes +1; entering above contributes -1
            sign = np.where(det[ti][None, :] > 0.0, 1, -1)
            winding += np.sum(above * sign, axis=1)

        inside[cand_idx] = winding != 0
        return inside

    def sdf(self, points: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate exact signed Euclidean distance to the triangle mesh surface."""
        pts = np.asarray(points, dtype=np.float64)
        p_chunk = 2048
        dist = np.empty(len(pts), dtype=np.float64)
        for p0 in range(0, len(pts), p_chunk):
            p1 = min(len(pts), p0 + p_chunk)
            d2 = _closest_point_on_triangles_sq(pts[p0:p1], self._v0, self._v1, self._v2)
            dist[p0:p1] = np.sqrt(np.maximum(d2, 0.0))
        inside = self.contains(pts)
        dist[inside] *= -1.0
        return dist

    def voxelize(self, grid: UniformGrid | NonuniformGrid) -> NDArray[np.bool_]:
        """Fast scanline-winding grid voxelization.

        Returns ``~contains_grid(grid)`` when ``is_solid=True`` (FDTD air mask around a solid
        CAD obstacle), or ``contains_grid(grid)`` when ``is_solid=False`` (air cavity mesh).
        """
        inside = self.contains_grid(grid)
        return ~inside if self.is_solid else inside


def voxelize_solids(
    grid: UniformGrid | NonuniformGrid,
    solids: Iterable[TriangleMesh | str | Path | Any],
    *,
    scale: float = 1.0,
) -> NDArray[np.bool_]:
    """Carve one or more solid meshes/STLs/Manifolds out of a free-air FDTD grid.

    Args:
        grid: Target ``UniformGrid`` or ``NonuniformGrid``.
        solids: Iterable of :class:`TriangleMesh`, STL paths, or ``manifold3d.Manifold`` parts.
        scale: Coordinate scale applied when converting raw STLs or Manifolds (e.g. ``1e-3``
            for millimeter CAD models; ignored for already-constructed :class:`TriangleMesh`).

    Returns:
        Boolean ``air_mask`` of shape ``grid.shape`` where ``True`` = air and ``False`` = solid.
    """
    air_mask = np.ones(grid.shape, dtype=bool)
    for item in solids:
        if isinstance(item, TriangleMesh):
            mesh = item
        elif isinstance(item, (str, Path)):
            mesh = TriangleMesh.from_stl(item, scale=scale, is_solid=True)
        else:
            mesh = TriangleMesh.from_manifold(item, scale=scale, is_solid=True)
        air_mask &= ~mesh.contains_grid(grid)
    return air_mask
