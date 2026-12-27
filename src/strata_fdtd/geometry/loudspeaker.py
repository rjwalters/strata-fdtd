"""
Loudspeaker enclosure builder API.

This module provides a high-level builder API for constructing loudspeaker
cabinet geometries. It uses CSG operations internally to build complex
enclosures from simple components.

Classes:
    LoudspeakerEnclosure: High-level builder for speaker cabinets
    EnclosureSimulationDomain: Ready-to-run free-field FDTD domain around an enclosure

Factory Functions:
    tower_speaker: 3-way tower speaker enclosure
    bookshelf_speaker: 2-way bookshelf speaker with bass reflex port

Example:
    >>> from strata_fdtd import LoudspeakerEnclosure, UniformGrid
    >>>
    >>> # Build a bookshelf speaker
    >>> enc = LoudspeakerEnclosure(external_size=(0.2, 0.25, 0.35))
    >>> enc.add_driver((0.1, 0.25), 0.025, baffle_face="front", name="tweeter")
    >>> enc.add_driver((0.1, 0.12), 0.065, baffle_face="front", name="woofer")
    >>> enc.add_port((0.1, 0.05), 0.05, 0.15, baffle_face="front")
    >>>
    >>> # Build and voxelize
    >>> geometry = enc.build()
    >>> grid = UniformGrid(shape=(100, 125, 175), resolution=2e-3)
    >>> mask = geometry.voxelize(grid)
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from strata_fdtd.core.grid import UniformGrid
from strata_fdtd.geometry.resonator import HelmholtzResonator, helmholtz_array
from strata_fdtd.geometry.sdf import (
    Box,
    Cone,
    Cylinder,
    Difference,
    SDFPrimitive,
    Translate,
    Union,
)

if TYPE_CHECKING:
    from strata_fdtd.core.solver import CircularMembraneSource


class _RoundedBox(Box):
    """Axis-aligned box SDF with rounded edges/corners preserving outer ``size``."""

    def __init__(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        rounding: float,
    ) -> None:
        super().__init__(center=center, size=size)
        max_r = 0.5 * float(np.min(self.size))
        if rounding < 0 or rounding >= max_r:
            raise ValueError(
                f"rounding ({rounding}) must satisfy 0 <= rounding < {max_r:.4f}"
            )
        self.rounding = float(rounding)

    def sdf(self, points: NDArray[np.floating]) -> NDArray[np.floating]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be Nx3 array, got shape {points.shape}")
        r = self.rounding
        half_core = 0.5 * self.size - r
        q = np.abs(points - self.center) - half_core
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside - r


def _make_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    rounding: float = 0.0,
) -> Box:
    """Create a sharp or edge-rounded :class:`Box` primitive."""
    if rounding <= 0.0:
        return Box(center=center, size=size)
    try:
        return Box(center=center, size=size, rounding=rounding)  # type: ignore[call-arg]
    except TypeError:
        return _RoundedBox(center=center, size=size, rounding=rounding)


@dataclass
class EnclosureSimulationDomain:
    """Ready-to-run free-field FDTD simulation domain around a :class:`LoudspeakerEnclosure`.

    Attributes:
        grid: :class:`UniformGrid` enclosing the cabinet, free-air margin, and PML layer.
        air_mask: Boolean 3D geometry array (``True`` = air, ``False`` = solid cabinet walls),
            ready for ``solver.set_geometry(domain.air_mask)``.
        enclosure_translated: Copy of the enclosure translated to its free-field ``origin``.
        near_field_box_bounds: Inclusive cell-index bounds ``((i0, i1), (j0, j1), (k0, k1))``
            surrounding the speaker inside the non-PML air region for :class:`NearFieldBox`.
        acoustic_center: 3D coordinates ``(x, y, z)`` of the primary baffle acoustic center.
        forward_axis: Outward unit vector ``(fx, fy, fz)`` perpendicular to the primary baffle.
    """

    grid: UniformGrid
    air_mask: NDArray[np.bool_]
    enclosure_translated: LoudspeakerEnclosure
    near_field_box_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    acoustic_center: tuple[float, float, float]
    forward_axis: tuple[float, float, float]


@dataclass
class LoudspeakerEnclosure:
    """High-level builder for loudspeaker cabinet simulation geometry.

    Uses a CSG approach internally: start with solid box, subtract
    internal cavities and driver/port cutouts.

    Args:
        external_size: (width, depth, height) in meters
        wall_thickness: Wall thickness in meters (default 19mm MDF)
        origin: Minimum exterior corner (x0, y0, z0) in meters (default (0, 0, 0))
        baffle_rounding: Edge rounding radius in meters for cabinet diffraction
            modeling (default 0.0 for sharp edges)

    Example:
        >>> enc = LoudspeakerEnclosure(external_size=(0.2, 0.25, 0.4))
        >>> enc.add_driver((0.1, 0.35), 0.13, baffle_face="front")
        >>> enc.add_port((0.1, 0.1), 0.05, 0.15, baffle_face="front")
        >>> geometry = enc.build()
    """

    external_size: tuple[float, float, float]  # (width, depth, height) in meters
    wall_thickness: float = 0.019  # 19mm MDF default
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    baffle_rounding: float = 0.0
    # How far outside its face get_membrane_sources() puts each driver, in meters
    source_standoff: float = field(default=0.0, kw_only=True)

    # Internal lists for components (initialized in __post_init__)
    _drivers: list[dict] = field(default_factory=list, init=False, repr=False)
    _ports: list[dict] = field(default_factory=list, init=False, repr=False)
    _chambers: list[dict] = field(default_factory=list, init=False, repr=False)
    _bracing: list[dict] = field(default_factory=list, init=False, repr=False)
    _absorbers: list[dict] = field(default_factory=list, init=False, repr=False)
    _resonators: list[dict] = field(default_factory=list, init=False, repr=False)

    # Geometry components (initialized in __post_init__)
    _shell: SDFPrimitive = field(init=False, repr=False)
    _cavity: SDFPrimitive = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize geometry components."""
        if self.wall_thickness <= 0:
            raise ValueError(
                f"wall_thickness must be positive, got {self.wall_thickness}"
            )
        max_wall = 0.5 * min(self.external_size)
        if self.wall_thickness >= max_wall:
            raise ValueError(
                f"wall_thickness ({self.wall_thickness}) must be < {max_wall:.4g} "
                "so the cabinet keeps an interior cavity"
            )
        if self.baffle_rounding < 0:
            raise ValueError(
                f"baffle_rounding must be non-negative, got {self.baffle_rounding}"
            )
        max_rounding = 0.5 * min(self.external_size)
        if self.baffle_rounding >= max_rounding:
            raise ValueError(
                f"baffle_rounding ({self.baffle_rounding}) must be < {max_rounding:.4f}"
            )

        # Initialize component lists
        self._drivers = []
        self._ports = []
        self._chambers = []
        self._bracing = []
        self._absorbers = []
        self._resonators = []

        # Build external shell in local [0, W] x [0, D] x [0, H] coordinates
        box_center = tuple(float(v) for v in np.array(self.external_size) / 2.0)
        outer = _make_box(
            center=box_center,  # type: ignore[arg-type]
            size=self.external_size,
            rounding=self.baffle_rounding,
        )
        inner_size = tuple(s - 2 * self.wall_thickness for s in self.external_size)
        inner_rounding = max(0.0, self.baffle_rounding - self.wall_thickness)
        inner = _make_box(
            center=box_center,  # type: ignore[arg-type]
            size=inner_size,  # type: ignore[arg-type]
            rounding=inner_rounding,
        )
        self._shell = Difference(outer, inner)
        self._cavity = inner  # Internal air volume

    def with_origin(self, origin: tuple[float, float, float]) -> LoudspeakerEnclosure:
        """Return a copy of this enclosure positioned at ``origin``."""
        cloned = LoudspeakerEnclosure(
            external_size=self.external_size,
            wall_thickness=self.wall_thickness,
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            baffle_rounding=self.baffle_rounding,
            source_standoff=self.source_standoff,
        )
        cloned._drivers = copy.deepcopy(self._drivers)
        cloned._ports = copy.deepcopy(self._ports)
        cloned._chambers = copy.deepcopy(self._chambers)
        cloned._bracing = copy.deepcopy(self._bracing)
        cloned._absorbers = copy.deepcopy(self._absorbers)
        cloned._resonators = copy.deepcopy(self._resonators)
        return cloned

    def add_driver(
        self,
        position: tuple[float, float],  # (x, y) on baffle
        diameter: float,
        mounting_depth: float = 0.0,
        baffle_face: Literal["front", "back", "top", "bottom", "left", "right"] = "front",
        name: str | None = None,
        waveform: Any | None = None,
        mode: tuple[int, int] = (0, 1),
    ) -> LoudspeakerEnclosure:
        """Add driver cutout on specified baffle face.

        Args:
            position: (x, y) position on baffle face
            diameter: Driver frame diameter
            mounting_depth: How deep the driver sits into baffle
            baffle_face: Which face to mount driver on
            name: Optional name for reference
            waveform: If provided, creates membrane source at this position.
                Must be an object with a .waveform(t, dt) method (e.g., GaussianPulse).
            mode: Membrane mode indices (m, n) for the source. Default (0, 1)
                is the fundamental mode with maximum displacement at center.

        Returns:
            self for method chaining
        """
        self._drivers.append({
            "position": position,
            "diameter": diameter,
            "depth": mounting_depth,
            "face": baffle_face,
            "name": name or f"driver_{len(self._drivers)}",
            "waveform": waveform,
            "mode": mode,
        })
        return self

    def add_port(
        self,
        position: tuple[float, float],  # (x, y) on baffle
        diameter: float,
        length: float,
        baffle_face: str = "front",
        flare_ratio: float = 1.0,  # mouth/throat ratio
        flare_length: float = 0.0,  # Length of flared section
    ) -> LoudspeakerEnclosure:
        """Add bass reflex port."""
        self._ports.append({
            "position": position,
            "diameter": diameter,
            "length": length,
            "face": baffle_face,
            "flare_ratio": flare_ratio,
            "flare_length": flare_length,
        })
        return self

    def add_chamber_divider(
        self,
        z_position: float,
        thickness: float = 0.019,
        hole_positions: list[tuple[float, float, float]] | None = None,  # (x, y, diameter)
    ) -> LoudspeakerEnclosure:
        """Add horizontal divider creating separate chambers."""
        self._chambers.append({
            "z": z_position,
            "thickness": thickness,
            "holes": hole_positions or [],
        })
        return self

    def add_brace(
        self,
        start: tuple[float, float, float],
        end: tuple[float, float, float],
        width: float,
        height: float,
    ) -> LoudspeakerEnclosure:
        """Add internal brace beam."""
        self._bracing.append({
            "start": start,
            "end": end,
            "width": width,
            "height": height,
        })
        return self

    def add_absorber_region(
        self,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        material_id: int = 1,
    ) -> LoudspeakerEnclosure:
        """Define region filled with absorbing material."""
        self._absorbers.append({
            "bounds": bounds,
            "material_id": material_id,
        })
        return self

    def add_helmholtz_array(
        self,
        region_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        frequency_range: tuple[float, float],
        n_resonators: int,
    ) -> LoudspeakerEnclosure:
        """Add array of Helmholtz resonators."""
        self._resonators.append({
            "bounds": region_bounds,
            "freq_range": frequency_range,
            "n": n_resonators,
        })
        return self

    def build(self) -> SDFPrimitive:
        """Construct final CSG geometry (translated by ``origin`` when non-zero)."""
        # Start with shell
        parts = [self._shell]
        subtractions = []

        # Add chamber dividers
        for chamber in self._chambers:
            divider = self._make_divider(chamber)
            parts.append(divider)
            # Add holes through divider
            for x, y, d in chamber["holes"]:
                hole = self._make_divider_hole(x, y, chamber["z"], chamber["thickness"], d)
                subtractions.append(hole)

        # Add bracing
        for brace in self._bracing:
            parts.append(self._make_brace(brace))

        # Build solid structure
        solid = Union(*parts) if len(parts) > 1 else parts[0]

        # Subtract driver cutouts
        for driver in self._drivers:
            cutout = self._make_driver_cutout(driver)
            subtractions.append(cutout)

        # Subtract port tubes
        for port in self._ports:
            port_geo = self._make_port(port)
            subtractions.append(port_geo)

        # Apply all subtractions
        if subtractions:
            solid = Difference(solid, *subtractions)

        # Add Helmholtz resonator arrays
        for hr_spec in self._resonators:
            resonators = self._build_helmholtz_array(hr_spec)
            for resonator in resonators:
                # Resonators are air cavities - subtract from solid
                solid = Difference(solid, resonator)

        if any(coord != 0.0 for coord in self.origin):
            solid = Translate(solid, self.origin)

        return solid

    def build_free_field_domain(
        self,
        resolution: float,
        air_margin: float = 0.06,
        pml_depth: int = 8,
    ) -> EnclosureSimulationDomain:
        """Build a free-field FDTD domain, air mask, and Huygens box around the speaker.

        Positions the enclosure inside ``pml_depth * resolution + air_margin`` of
        surrounding free air on all 6 sides, voxelizes the solid cabinet walls into
        an FDTD ``air_mask`` (``True`` = air, ``False`` = solid cabinet walls), and
        computes ready-to-use :class:`NearFieldBox` cell-index bounds sitting outside
        the cabinet and safely inside the PML.

        Args:
            resolution: Uniform grid cell size in meters.
            air_margin: Minimum free-air buffer between cabinet and PML in meters
                (default 0.06 m).
            pml_depth: Absorbing PML thickness in cells (default 8).

        Returns:
            :class:`EnclosureSimulationDomain` ready for :class:`FDTDSolver` and
            :class:`NearFieldBox`.

        Warns:
            UserWarning: Voxelization samples cell centers, so a wall thinner
                than ``resolution`` can fall between cell planes and vanish,
                joining the cavity to the outside air. The bare shell is voxelized
                once more on the cabinet's own cells to test that the cavity is
                still sealed; walls without any cell center are named. Use a
                ``resolution`` no larger than ``wall_thickness`` or a thicker wall.
        """
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if air_margin <= 0:
            raise ValueError(f"air_margin must be positive, got {air_margin}")
        if pml_depth < 1:
            raise ValueError(f"pml_depth must be >= 1, got {pml_depth}")

        # Guarantee >= 4 air cells between cabinet and PML so NearFieldBox at pml_depth + 2
        # has >= 2 free-air cells outside the cabinet (and outside baffle-mounted membranes)
        air_cells = max(4, int(np.ceil(air_margin / resolution)))
        margin_cells = int(pml_depth) + air_cells

        w, d, h = self.external_size
        cab_nx = int(np.ceil(w / resolution))
        cab_ny = int(np.ceil(d / resolution))
        cab_nz = int(np.ceil(h / resolution))

        nx = cab_nx + 2 * margin_cells
        ny = cab_ny + 2 * margin_cells
        nz = cab_nz + 2 * margin_cells

        grid = UniformGrid(shape=(nx, ny, nz), resolution=resolution)

        # The -0.25*dx alignment keeps cell centers off the cabinet faces. Half a cell
        # of standoff then puts each membrane in the first air plane outside its face.
        offset = (margin_cells - 0.25) * resolution
        translated_enc = self.with_origin((offset, offset, offset))
        translated_enc.source_standoff = 0.5 * resolution
        solid = translated_enc.build()
        air_mask = ~solid.voxelize(grid)

        lo = margin_cells - 1
        axis_coords = (
            np.asarray(grid.x_coords, dtype=np.float64)[lo : lo + cab_nx + 2],
            np.asarray(grid.y_coords, dtype=np.float64)[lo : lo + cab_ny + 2],
            np.asarray(grid.z_coords, dtype=np.float64)[lo : lo + cab_nz + 2],
        )
        leaks, bare_walls = self._shell_sealing(axis_coords, translated_enc.origin)
        if leaks:
            if bare_walls:
                where = (
                    f"no cell centers fall inside the {', '.join(bare_walls)} wall(s), "
                    "which vanish from the grid"
                )
            else:
                where = (
                    "the walls leave gaps between cell centers (rounded edges and "
                    "corners first)"
                )
            warnings.warn(
                f"wall_thickness={self.wall_thickness:.4g} m is not resolved at "
                f"resolution={resolution:.4g} m: {where}, so the cabinet cavity leaks "
                "into the outside air. Use a resolution no larger than the wall "
                "thickness or a thicker wall.",
                UserWarning,
                stacklevel=2,
            )

        nfb_margin = int(pml_depth) + 2
        nfb_bounds = (
            (nfb_margin, nx - 1 - nfb_margin),
            (nfb_margin, ny - 1 - nfb_margin),
            (nfb_margin, nz - 1 - nfb_margin),
        )

        primary_face = self._drivers[0]["face"] if self._drivers else "front"
        forward_axis = self._face_to_outward_vector(primary_face)

        # Reference acoustic center: tweeter center if present, else driver centroid or front center
        tweeters = [
            drv for drv in translated_enc._drivers if "tweeter" in drv["name"].lower()
        ]
        if tweeters:
            acoustic_center = translated_enc._driver_position_to_3d(tweeters[0])
        elif translated_enc._drivers:
            pts = np.array(
                [
                    translated_enc._driver_position_to_3d(drv)
                    for drv in translated_enc._drivers
                    if drv["face"] == primary_face
                ],
                dtype=np.float64,
            )
            mean_pt = np.mean(pts, axis=0)
            acoustic_center = (float(mean_pt[0]), float(mean_pt[1]), float(mean_pt[2]))
        else:
            ox, oy, oz = translated_enc.origin
            acoustic_center = (ox + 0.5 * w, oy, oz + 0.5 * h)

        return EnclosureSimulationDomain(
            grid=grid,
            air_mask=air_mask,
            enclosure_translated=translated_enc,
            near_field_box_bounds=nfb_bounds,
            acoustic_center=acoustic_center,
            forward_axis=forward_axis,
        )

    def _shell_sealing(
        self,
        axis_coords: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        origin: tuple[float, float, float],
    ) -> tuple[bool, list[str]]:
        """Test whether the bare cabinet shell still seals the cavity once voxelized.

        Voxelization samples cell centers, so a wall thinner than the grid spacing
        can fall between cell planes and vanish. The bare shell (no driver or port
        cutouts) is voxelized on the cabinet's own cell block padded with one cell
        of outside air, evaluating the same ``Translate(shell, origin)`` SDF at the
        same cell-center coordinates as :meth:`build_free_field_domain` so that
        boundary-tie cells resolve identically.

        Args:
            axis_coords: Cell-center coordinates along ``(x, y, z)`` of the padded
                cabinet cell block.
            origin: Translated cabinet origin (minimum exterior corner).

        Returns:
            ``(leaks, bare_walls)``: whether the cavity connects to the outside air
            through the voxelized shell, and the flat walls that contain no cell
            center (empty when the gap is elsewhere, e.g. through rounded edges).
        """
        t = self.wall_thickness
        rel = [
            np.asarray(c, dtype=np.float64) - o
            for c, o in zip(axis_coords, origin, strict=True)
        ]
        pts = np.stack(np.meshgrid(*axis_coords, indexing="ij"), axis=-1)
        shell = Translate(self._shell, origin)
        block = shell.contains(pts.reshape(-1, 3)).reshape(pts.shape[:-1])
        labels, _ = ndimage.label(~block)
        centre = tuple(
            int(np.argmin(np.abs(r - 0.5 * s)))
            for r, s in zip(rel, self.external_size, strict=True)
        )
        leaks = bool(labels[centre] == labels[0, 0, 0])

        wall_faces = (("left", "right"), ("front", "back"), ("bottom", "top"))
        bare_walls: list[str] = []
        for axis, (lo_name, hi_name) in enumerate(wall_faces):
            index = tuple(slice(None) if a == axis else centre[a] for a in range(3))
            line = block[index]
            hi_face = self.external_size[axis]
            for name, face in ((lo_name, 0.0), (hi_name, hi_face - t)):
                in_wall = (rel[axis] >= face - 1e-9) & (rel[axis] <= face + t + 1e-9)
                if not np.any(line & in_wall):
                    bare_walls.append(name)
        return leaks, bare_walls

    def get_material_regions(self) -> list[tuple[SDFPrimitive, int]]:
        """Get absorber regions with material IDs."""
        regions = []
        ox, oy, oz = self.origin
        offset = np.array([ox, oy, oz], dtype=np.float64)
        for absorber in self._absorbers:
            min_corner, max_corner = absorber["bounds"]
            center = tuple(np.mean([min_corner, max_corner], axis=0) + offset)
            size = tuple(np.abs(np.array(max_corner) - np.array(min_corner)))
            box = Box(center=center, size=size)  # type: ignore[arg-type]
            regions.append((box, absorber["material_id"]))
        return regions

    def get_membrane_sources(self) -> list[CircularMembraneSource]:
        """Generate membrane sources for all drivers with waveforms."""
        # Import here to avoid circular dependency
        from strata_fdtd.core.solver import CircularMembraneSource

        sources = []

        for driver in self._drivers:
            if driver["waveform"] is None:
                continue

            # Convert 2D baffle position to 3D center
            face_center = self._driver_position_to_3d(driver)
            outward = self._face_to_outward_vector(driver["face"])
            center = tuple(
                c + self.source_standoff * n for c, n in zip(face_center, outward, strict=True)
            )
            normal = self._face_to_normal_axis(driver["face"])

            source = CircularMembraneSource(
                center=center,
                radius=driver["diameter"] / 2,
                normal_axis=normal,
                waveform=driver["waveform"],
                mode=driver["mode"],
            )
            sources.append(source)

        return sources

    def _driver_position_to_3d(
        self, driver: dict
    ) -> tuple[float, float, float]:
        """Convert 2D baffle position to 3D coordinates (including ``origin``)."""
        pos_2d = driver["position"]
        face = driver["face"]
        w, d, h = self.external_size
        ox, oy, oz = self.origin

        if face == "front":
            return (ox + pos_2d[0], oy + 0.0, oz + pos_2d[1])
        elif face == "back":
            return (ox + pos_2d[0], oy + d, oz + pos_2d[1])
        elif face == "top":
            return (ox + pos_2d[0], oy + pos_2d[1], oz + h)
        elif face == "bottom":
            return (ox + pos_2d[0], oy + pos_2d[1], oz + 0.0)
        elif face == "left":
            return (ox + 0.0, oy + pos_2d[0], oz + pos_2d[1])
        elif face == "right":
            return (ox + w, oy + pos_2d[0], oz + pos_2d[1])
        else:
            raise ValueError(f"Unknown face: {face}")

    def _face_to_normal_axis(self, face: str) -> Literal["x", "y", "z"]:
        """Convert face name to normal axis."""
        axis_map: dict[str, Literal["x", "y", "z"]] = {
            "front": "y",
            "back": "y",
            "left": "x",
            "right": "x",
            "top": "z",
            "bottom": "z",
        }
        if face not in axis_map:
            raise ValueError(f"Unknown face: {face}")
        return axis_map[face]

    @staticmethod
    def _face_to_outward_vector(face: str) -> tuple[float, float, float]:
        """Return outward unit normal vector for a baffle face."""
        vec_map: dict[str, tuple[float, float, float]] = {
            "front": (0.0, -1.0, 0.0),
            "back": (0.0, 1.0, 0.0),
            "left": (-1.0, 0.0, 0.0),
            "right": (1.0, 0.0, 0.0),
            "top": (0.0, 0.0, 1.0),
            "bottom": (0.0, 0.0, -1.0),
        }
        if face not in vec_map:
            raise ValueError(f"Unknown face: {face}")
        return vec_map[face]

    # === Helper methods for building geometry ===

    def _build_helmholtz_array(self, spec: dict) -> list[HelmholtzResonator]:
        """Build array of detuned Helmholtz resonators."""
        bounds = spec["bounds"]
        freq_range = spec["freq_range"]
        n_resonators = spec["n"]

        min_corner, max_corner = bounds
        center = tuple(np.mean([min_corner, max_corner], axis=0))
        size = tuple(np.abs(np.array(max_corner) - np.array(min_corner)))
        region = Box(center=center, size=size)  # type: ignore[arg-type]

        resonators = helmholtz_array(
            region=region,
            frequency_range=freq_range,
            n_resonators=n_resonators,
            spacing="log",
            cavity_shape="box",
            neck_length=0.01,
            neck_radius=0.003,
        )

        return resonators

    def _make_divider(self, chamber: dict) -> SDFPrimitive:
        """Create chamber divider box."""
        w, d, _h = self.external_size
        z = chamber["z"]
        t = chamber["thickness"]

        inner_w = w - 2 * self.wall_thickness
        inner_d = d - 2 * self.wall_thickness

        return Box(
            center=(w / 2, d / 2, z),
            size=(inner_w, inner_d, t),
        )

    def _make_divider_hole(
        self, x: float, y: float, z: float, thickness: float, diameter: float
    ) -> SDFPrimitive:
        """Create hole through chamber divider."""
        p1 = (x, y, z - thickness / 2 - 0.001)
        p2 = (x, y, z + thickness / 2 + 0.001)
        return Cylinder(p1=p1, p2=p2, radius=diameter / 2)

    def _make_brace(self, brace: dict) -> SDFPrimitive:
        """Create internal bracing beam."""
        start = np.array(brace["start"])
        end = np.array(brace["end"])
        width = brace["width"]
        height = brace["height"]

        center = (start + end) / 2
        length = float(np.linalg.norm(end - start))

        return Box(
            center=tuple(center),  # type: ignore[arg-type]
            size=(width, height, length),
        )

    def _make_driver_cutout(self, driver: dict) -> SDFPrimitive:
        """Create driver mounting recess, ``mounting_depth`` deep from its own face."""
        pos_2d = driver["position"]
        diameter = driver["diameter"]
        depth = driver["depth"]
        face = driver["face"]

        w, d, h = self.external_size

        if face == "front":
            x, z = pos_2d
            p1 = (x, -0.001, z)
            p2 = (x, depth, z)
        elif face == "back":
            x, z = pos_2d
            p1 = (x, d - depth, z)
            p2 = (x, d + 0.001, z)
        elif face == "top":
            x, y = pos_2d
            p1 = (x, y, h - depth)
            p2 = (x, y, h + 0.001)
        elif face == "bottom":
            x, y = pos_2d
            p1 = (x, y, -0.001)
            p2 = (x, y, depth)
        elif face == "left":
            y, z = pos_2d
            p1 = (-0.001, y, z)
            p2 = (depth, y, z)
        elif face == "right":
            y, z = pos_2d
            p1 = (w - depth, y, z)
            p2 = (w + 0.001, y, z)
        else:
            raise ValueError(f"Unknown baffle face: {face}")

        return Cylinder(p1=p1, p2=p2, radius=diameter / 2)

    def _make_port(self, port: dict) -> SDFPrimitive:
        """Create bass reflex port tube."""
        pos_2d = port["position"]
        diameter = port["diameter"]
        length = port["length"]
        face = port["face"]
        flare_ratio = port["flare_ratio"]
        flare_length = port["flare_length"]

        w, d, h = self.external_size

        if face == "front":
            x, z = pos_2d
            p1 = (x, -0.001, z)
            p2 = (x, length, z)
        elif face == "back":
            x, z = pos_2d
            p1 = (x, d + 0.001, z)
            p2 = (x, d - length, z)
        elif face == "top":
            x, y = pos_2d
            p1 = (x, y, h + 0.001)
            p2 = (x, y, h - length)
        elif face == "bottom":
            x, y = pos_2d
            p1 = (x, y, -0.001)
            p2 = (x, y, length)
        elif face == "left":
            y, z = pos_2d
            p1 = (-0.001, y, z)
            p2 = (length, y, z)
        elif face == "right":
            y, z = pos_2d
            p1 = (w + 0.001, y, z)
            p2 = (w - length, y, z)
        else:
            raise ValueError(f"Unknown baffle face: {face}")

        if flare_ratio > 1.0 and flare_length > 0:
            mouth_r = diameter / 2 * flare_ratio
            throat_r = diameter / 2
            return Cone(p1=p1, p2=p2, r1=mouth_r, r2=throat_r)
        else:
            return Cylinder(p1=p1, p2=p2, radius=diameter / 2)


def tower_speaker(
    width: float,
    depth: float,
    height: float,
    woofer_diameter: float,
    midrange_diameter: float,
    tweeter_diameter: float,
) -> LoudspeakerEnclosure:
    """Create a basic 3-way tower speaker enclosure."""
    enc = LoudspeakerEnclosure(
        external_size=(width, depth, height),
    )

    cx = width / 2

    enc.add_driver((cx, height * 0.85), tweeter_diameter, baffle_face="front", name="tweeter")
    enc.add_driver((cx, height * 0.6), midrange_diameter, baffle_face="front", name="midrange")
    enc.add_driver((cx, height * 0.25), woofer_diameter, baffle_face="front", name="woofer")

    enc.add_chamber_divider(z_position=height * 0.45)
    enc.add_chamber_divider(z_position=height * 0.75)

    return enc


def bookshelf_speaker(
    width: float,
    depth: float,
    height: float,
    woofer_diameter: float,
    tweeter_diameter: float,
    port_diameter: float = 0.05,
    port_length: float = 0.15,
) -> LoudspeakerEnclosure:
    """Create a basic 2-way bookshelf speaker enclosure."""
    enc = LoudspeakerEnclosure(
        external_size=(width, depth, height),
    )

    cx = width / 2

    enc.add_driver((cx, height * 0.75), tweeter_diameter, baffle_face="front", name="tweeter")
    enc.add_driver((cx, height * 0.35), woofer_diameter, baffle_face="front", name="woofer")
    enc.add_port((cx, height * 0.15), port_diameter, port_length, baffle_face="back")

    return enc
