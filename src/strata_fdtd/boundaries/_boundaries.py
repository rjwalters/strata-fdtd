"""
Boundary conditions for FDTD acoustic simulation.

This module provides boundary condition implementations:
    - RigidBoundary: Perfect reflection (built into solver)
    - PML: Perfectly Matched Layer for absorption
    - ABCFirstOrder: First-order Mur absorbing boundary
    - RadiationImpedance: Partial reflection for open pipe simulations

Boundary Selection Guide
------------------------

**PML (Perfectly Matched Layer)**:
- Best for: Simulating infinite/anechoic space, measuring impulse responses
- Absorbs outgoing waves with minimal reflection
- Trade-offs: Uses additional memory for auxiliary arrays, absorbs standing
  wave energy (not suitable for resonance analysis in open pipes)

**ABCFirstOrder (Mur ABC)**:
- Best for: Quick tests, memory-constrained simulations
- Simpler than PML, lower memory footprint
- Trade-offs: Higher reflection than PML, especially at oblique angles

**RadiationImpedance**:
- Best for: Open pipe simulations, mode analysis with partial radiation
- Allows configurable reflection coefficient (0=absorbing, 1=rigid)
- Preserves standing wave energy while allowing some radiation
- Trade-offs: Simplified model (constant R), not physically accurate
  frequency-dependent impedance

**RigidBoundary**:
- Best for: Closed cavities, solid boundaries
- Perfect reflection, no energy loss
- Built into geometry handling (implicit at solid interfaces)

Example: Open Pipe Mode Analysis
--------------------------------
For detecting resonant modes in an open pipe:

    # PML absorbs too much - modes decay quickly
    solver_pml = FDTDSolver(shape=(100, 20, 20), resolution=2e-3)
    solver_pml.add_boundary(PML(depth=10, axis='x'))  # 0% mode detection

    # RadiationImpedance preserves standing waves
    solver_rad = FDTDSolver(shape=(100, 20, 20), resolution=2e-3)
    solver_rad.add_boundary(RadiationImpedance(
        axis='x', side='high', reflection_coeff=0.85
    ))  # Modes detectable with ~1% frequency error

The PML implementation uses a convolutional PML (CPML) formulation
for improved absorption at low frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

# Try to import native C++ kernels for accelerated PML
try:
    from strata_fdtd import _kernels

    _HAS_NATIVE = True
except ImportError:
    _kernels = None  # type: ignore[assignment]
    _HAS_NATIVE = False

if TYPE_CHECKING:
    from strata_fdtd.core.solver import FDTDSolver

CPML_ALPHA_MAX = 500.0
"""Frequency shift at the inner edge of the layer (1/s)."""

Profile = tuple[NDArray[np.float32], NDArray[np.float32]]


def layer_profiles(
    width: NDArray[np.floating],
    depth: int,
    c: float,
    dt: float,
    order: int = 3,
    alpha_max: float = CPML_ALPHA_MAX,
    max_sigma: float | None = None,
    reflection: float = 1e-6,
) -> tuple[Profile, Profile]:
    """Coefficients of a convolutional PML ``depth`` cells thick at both ends of an axis.

    ``width`` holds the widths of the axis's cells. Returns ``(faces, cells)``,
    each a pair ``(b, a)`` for the velocity and the pressure update. Every array
    has ``2 * depth`` entries: the low end of the axis first, then the high end.
    ``b`` is how much of a memory variable survives a step and ``a`` how a new
    gradient feeds it.

    ``max_sigma`` is the absorption at the outer edge; None chooses it for a
    theoretical reflection ``reflection`` at normal incidence.
    """
    edge = np.concatenate([[0.0], np.cumsum(width)])
    centre, total, n = (edge[:-1] + edge[1:]) / 2, edge[-1], len(width)
    low, high = edge[depth], total - edge[n - depth]
    thickness = np.repeat([low, high], depth)

    def profiles(at_low, at_high):
        depth_in = np.clip(np.concatenate([(low - at_low) / low, (at_high - (total - high)) / high]), 0.0, 1.0)
        peak = max_sigma
        if peak is None:
            peak = -(order + 1) * c * np.log(reflection) / (2 * thickness)
        sigma = peak * depth_in**order
        alpha = alpha_max * (1 - depth_in)
        b = np.exp(-(sigma + alpha) * dt)
        a = np.divide(sigma, sigma + alpha, out=np.zeros_like(sigma), where=sigma > 0) * (b - 1)
        return b.astype(np.float32), a.astype(np.float32)

    return profiles(edge[1:depth + 1], edge[n - depth:n]), profiles(centre[:depth], centre[n - depth:])


@dataclass
class RigidBoundary:
    """Rigid (perfectly reflecting) boundary condition.

    This is the default boundary at solid/air interfaces and domain edges.
    It's built into the solver's geometry handling, so this class is
    primarily for documentation and explicit specification.

    The rigid boundary condition enforces zero normal velocity at the
    boundary surface, resulting in perfect reflection.
    """

    def initialize(self, solver: FDTDSolver) -> None:
        """Initialize boundary (no-op for rigid)."""
        pass

    def apply_velocity(self, solver: FDTDSolver) -> None:
        """Apply to velocity fields (no-op, handled by geometry)."""
        pass

    def apply_pressure(self, solver: FDTDSolver) -> None:
        """Apply to pressure field (no-op for rigid)."""
        pass

    def reset(self) -> None:
        """Reset boundary state (no-op for rigid)."""
        pass


class PML:
    """Convolutional perfectly matched layer (CPML), an anechoic grid edge.

    Inside the layer the derivative along each absorbing axis is stretched by
    ``1 + sigma / (alpha + j w)``, so waves die away at any angle without being
    reflected. ``alpha`` keeps it working for the near field of a source that is
    much smaller than the wavelength, the usual case for a woofer.

    Args:
        depth: Number of cells in the layer (default: 10)
        axis: Which axes to apply PML ('all', 'x', 'y', 'z', or tuple)
        max_sigma: Absorption at the outer edge (1/s). None chooses it for a
            theoretical reflection of 1e-6 at normal incidence
        order: Polynomial order for the sigma profile (default: 3)
        alpha_max: Frequency shift at the inner edge (1/s)

    Keep at least a few cells between the layer and any solid or source.
    A material may continue into the layer. It is absorbed there too, though with
    a little more reflection than air, since the profile is chosen for air.

    Example:
        >>> solver = FDTDSolver(shape=(100, 100, 150), resolution=1e-3)
        >>> solver.add_boundary(PML(depth=10, axis='all'))
    """

    def __init__(
        self,
        depth: int = 10,
        axis: Literal["all", "x", "y", "z"] | tuple[str, ...] = "all",
        max_sigma: float | None = None,
        order: int = 3,
        alpha_max: float = CPML_ALPHA_MAX,
    ):
        if depth < 1:
            raise ValueError(f"PML depth must be at least 1, got {depth}")
        self.depth = depth
        self.order = order
        self.alpha_max = alpha_max
        if axis == "all":
            self.axes = ("x", "y", "z")
        elif isinstance(axis, str):
            self.axes = (axis,)
        else:
            self.axes = axis
        self._max_sigma = max_sigma
        self._initialized = False
        self._solver: FDTDSolver | None = None
        self._layers: list[dict] = []

    def initialize(self, solver: FDTDSolver) -> None:
        """Allocate memory variables and work out the coefficients for a solver."""
        self._solver = solver
        grid = solver.grid
        self._layers = []
        for name in self.axes:
            axis = "xyz".index(name)
            n = solver.shape[axis]
            d = min(self.depth, (n - 1) // 2)
            if d < 1:
                raise ValueError(f"The grid is too thin for a PML along {name}")
            if grid.is_uniform:
                width = np.full(n, solver.dx)
                cv, cp = np.full(n - 1, solver._coeff_v), np.full(n, solver._coeff_p)
            else:
                width = np.asarray((grid.dx, grid.dy, grid.dz)[axis], dtype=float)
                spacing = solver._spacing_arrays
                cv = solver._coeff_v_base * spacing[f"inv_d{name}_face"]
                cp = solver._coeff_p_base * spacing[f"inv_d{name}_cell"]
            faces, cells = layer_profiles(
                width, d, solver.c, solver.dt, self.order, self.alpha_max, self._max_sigma)
            shape = [2, *solver.shape]
            shape[axis + 1] = d
            self._layers.append({
                "axis": axis,
                "velocity": (*faces, np.concatenate([cv[:d], cv[n - 1 - d:]]).astype(np.float32)),
                "pressure": (*cells, np.concatenate([cp[:d], cp[n - d:]]).astype(np.float32)),
                "psi_p": np.zeros(shape, dtype=np.float32),
                "psi_v": np.zeros(shape, dtype=np.float32),
            })
        self._initialized = True

    def velocity_step(self, solver: FDTDSolver) -> None:
        """Add the layer's share of the pressure gradient to the velocities.

        Called inside the solver's velocity update. Materials, rigid walls and
        drivers then act on the sum.
        """
        for layer in self._layers:
            target = (solver.vx, solver.vy, solver.vz)[layer["axis"]]
            self._update(solver, target, solver.p, None, layer, "velocity", "psi_p", True)

    def apply_velocity(self, solver: FDTDSolver) -> None:
        """Nothing to do: see ``velocity_step``."""

    def apply_pressure(self, solver: FDTDSolver) -> None:
        """Nothing to do: see ``pressure_step``."""

    def pressure_step(self, solver: FDTDSolver) -> None:
        """Add the layer's share of the velocity divergence to the pressure."""
        for layer in self._layers:
            source = (solver.vx, solver.vy, solver.vz)[layer["axis"]]
            self._update(solver, solver.p, source, solver.geometry, layer, "pressure", "psi_v", False)

    @staticmethod
    def _update(solver, target, source, air, layer, kind, memory, forward) -> None:
        b, a, coeff = layer[kind]
        psi, axis = layer[memory], layer["axis"]
        if _HAS_NATIVE and _kernels is not None and solver.using_native:
            _kernels.cpml_update(target, source, air, psi, b, a, coeff, axis, forward)
            return
        t, s = np.moveaxis(target, axis, 0), np.moveaxis(source, axis, 0)
        g = None if air is None else np.moveaxis(air, axis, 0)
        d, n = len(b) // 2, t.shape[0]
        for side in range(2):
            start = 0 if side == 0 else n - d - (1 if forward else 0)
            part, row = slice(start, start + d), slice(side * d, (side + 1) * d)
            if forward:
                diff = s[start + 1:start + d + 1] - s[part]
            else:
                diff = s[part].copy()
                skip = 1 if start == 0 else 0
                diff[skip:] -= s[start + skip - 1:start + d - 1]
            q = np.moveaxis(psi[side], axis, 0)
            q *= b[row, None, None]
            q += a[row, None, None] * diff
            add = coeff[row, None, None] * q
            t[part] += add if g is None else add * g[part]

    def reset(self) -> None:
        """Clear the memory variables."""
        for layer in self._layers:
            layer["psi_p"].fill(0)
            layer["psi_v"].fill(0)

    def get_interior_slice(self) -> tuple[slice, slice, slice]:
        """Get slice indices for the non-PML interior region.

        Useful for extracting results without PML artifacts.

        Returns:
            Tuple of slices (x_slice, y_slice, z_slice)
        """
        d = self.depth
        if self._solver is None:
            raise RuntimeError("PML not initialized")

        nx, ny, nz = self._solver.shape

        x_slice = slice(d, nx - d) if "x" in self.axes else slice(None)
        y_slice = slice(d, ny - d) if "y" in self.axes else slice(None)
        z_slice = slice(d, nz - d) if "z" in self.axes else slice(None)

        return (x_slice, y_slice, z_slice)

    @property
    def is_initialized(self) -> bool:
        """Check if PML has been initialized."""
        return self._initialized


class ABCFirstOrder:
    """First-order Absorbing Boundary Condition (Mur).

    A simpler alternative to PML that applies a one-way wave equation
    at the boundary. Less effective than PML but computationally cheaper.

    This is useful for quick tests or when PML memory overhead is a concern.

    Args:
        axis: Which axes to apply ABC ('all', 'x', 'y', 'z', or tuple)
    """

    def __init__(
        self,
        axis: Literal["all", "x", "y", "z"] | tuple[str, ...] = "all",
    ):
        if axis == "all":
            self.axes = ("x", "y", "z")
        elif isinstance(axis, str):
            self.axes = (axis,)
        else:
            self.axes = axis

        self._solver: FDTDSolver | None = None
        self._coeff: float = 0.0

        # Store previous boundary values
        self._p_prev_x0: NDArray[np.floating] | None = None
        self._p_prev_x1: NDArray[np.floating] | None = None
        self._p_prev_y0: NDArray[np.floating] | None = None
        self._p_prev_y1: NDArray[np.floating] | None = None
        self._p_prev_z0: NDArray[np.floating] | None = None
        self._p_prev_z1: NDArray[np.floating] | None = None

    def initialize(self, solver: FDTDSolver) -> None:
        """Initialize ABC arrays."""
        self._solver = solver
        nx, ny, nz = solver.shape

        # Mur coefficient: (c*dt - dx) / (c*dt + dx)
        self._coeff = (solver.c * solver.dt - solver.dx) / (
            solver.c * solver.dt + solver.dx
        )

        # Allocate boundary storage
        if "x" in self.axes:
            self._p_prev_x0 = np.zeros((ny, nz), dtype=np.float32)
            self._p_prev_x1 = np.zeros((ny, nz), dtype=np.float32)
        if "y" in self.axes:
            self._p_prev_y0 = np.zeros((nx, nz), dtype=np.float32)
            self._p_prev_y1 = np.zeros((nx, nz), dtype=np.float32)
        if "z" in self.axes:
            self._p_prev_z0 = np.zeros((nx, ny), dtype=np.float32)
            self._p_prev_z1 = np.zeros((nx, ny), dtype=np.float32)

    def apply_velocity(self, solver: FDTDSolver) -> None:
        """No velocity modification for Mur ABC."""
        pass

    def apply_pressure(self, solver: FDTDSolver) -> None:
        """Apply first-order Mur ABC to pressure boundaries."""
        if self._solver is None:
            return

        p = solver.p
        c = self._coeff

        # x boundaries
        if "x" in self.axes and self._p_prev_x0 is not None:
            # x = 0 boundary
            p[0, :, :] = self._p_prev_x0 + c * (p[1, :, :] - p[0, :, :])
            self._p_prev_x0 = p[1, :, :].copy()

            # x = nx-1 boundary
            p[-1, :, :] = self._p_prev_x1 + c * (p[-2, :, :] - p[-1, :, :])
            self._p_prev_x1 = p[-2, :, :].copy()

        # y boundaries
        if "y" in self.axes and self._p_prev_y0 is not None:
            p[:, 0, :] = self._p_prev_y0 + c * (p[:, 1, :] - p[:, 0, :])
            self._p_prev_y0 = p[:, 1, :].copy()

            p[:, -1, :] = self._p_prev_y1 + c * (p[:, -2, :] - p[:, -1, :])
            self._p_prev_y1 = p[:, -2, :].copy()

        # z boundaries
        if "z" in self.axes and self._p_prev_z0 is not None:
            p[:, :, 0] = self._p_prev_z0 + c * (p[:, :, 1] - p[:, :, 0])
            self._p_prev_z0 = p[:, :, 1].copy()

            p[:, :, -1] = self._p_prev_z1 + c * (p[:, :, -2] - p[:, :, -1])
            self._p_prev_z1 = p[:, :, -2].copy()

    def reset(self) -> None:
        """Reset stored boundary values."""
        if self._p_prev_x0 is not None:
            self._p_prev_x0.fill(0)
        if self._p_prev_x1 is not None:
            self._p_prev_x1.fill(0)
        if self._p_prev_y0 is not None:
            self._p_prev_y0.fill(0)
        if self._p_prev_y1 is not None:
            self._p_prev_y1.fill(0)
        if self._p_prev_z0 is not None:
            self._p_prev_z0.fill(0)
        if self._p_prev_z1 is not None:
            self._p_prev_z1.fill(0)


class RadiationImpedance:
    """Radiation impedance boundary for open pipe simulations.

    Models the acoustic impedance at a pipe opening, allowing partial
    reflection to sustain standing wave modes while still permitting
    energy radiation. This provides more realistic open-pipe behavior
    than PML (which absorbs too aggressively) or rigid boundaries
    (which reflect completely).

    The radiation impedance at a circular pipe opening is approximately:
        Z_rad ≈ ρc * (ka)² / 4  for ka << 1 (low frequency limit)

    This results in a frequency-dependent reflection coefficient:
        R = (Z_rad - ρc) / (Z_rad + ρc)

    For educational simulations, a simplified constant reflection
    coefficient can be used instead.

    Args:
        axis: Axis perpendicular to the open boundary ('x', 'y', or 'z')
        side: Which end of the axis ('low' for 0, 'high' for max)
        reflection_coeff: Reflection coefficient (0=absorbing, 1=rigid).
            If None, uses frequency-dependent radiation impedance.
        pipe_radius: Pipe radius in meters (for frequency-dependent mode).
            Required if reflection_coeff is None.

    Example:
        >>> # Open pipe with 50% energy reflection (constant)
        >>> solver = FDTDSolver(shape=(100, 20, 20), resolution=1e-3)
        >>> solver.add_boundary(RadiationImpedance(
        ...     axis='x', side='high', reflection_coeff=0.7
        ... ))

        >>> # Frequency-dependent radiation impedance
        >>> solver.add_boundary(RadiationImpedance(
        ...     axis='x', side='high', pipe_radius=0.01
        ... ))
    """

    def __init__(
        self,
        axis: Literal["x", "y", "z"],
        side: Literal["low", "high"],
        reflection_coeff: float | None = None,
        pipe_radius: float | None = None,
    ):
        self.axis = axis
        self.side = side

        if reflection_coeff is not None:
            if not 0.0 <= reflection_coeff <= 1.0:
                raise ValueError("reflection_coeff must be in [0, 1]")
            self._reflection_coeff = reflection_coeff
            self._frequency_dependent = False
        elif pipe_radius is not None:
            if pipe_radius <= 0:
                raise ValueError("pipe_radius must be positive")
            self._pipe_radius = pipe_radius
            self._frequency_dependent = True
            self._reflection_coeff = None  # Will be computed
        else:
            raise ValueError(
                "Must specify either reflection_coeff or pipe_radius"
            )

        self._solver: FDTDSolver | None = None
        self._initialized = False

        # Store previous boundary values for radiation impedance calculation
        self._p_prev: NDArray[np.floating] | None = None
        self._v_prev: NDArray[np.floating] | None = None

        # Pre-computed constants (set during initialization)
        self._coeff_a: float = 0.0  # Coefficient for outgoing wave
        self._coeff_b: float = 0.0  # Coefficient for incoming wave

    def initialize(self, solver: FDTDSolver) -> None:
        """Initialize radiation impedance boundary.

        Args:
            solver: The FDTD solver instance
        """
        self._solver = solver
        nx, ny, nz = solver.shape

        # Determine boundary slice shape
        if self.axis == "x":
            shape_2d = (ny, nz)
        elif self.axis == "y":
            shape_2d = (nx, nz)
        else:  # z
            shape_2d = (nx, ny)

        # Allocate storage for previous boundary values
        self._p_prev = np.zeros(shape_2d, dtype=np.float32)
        self._v_prev = np.zeros(shape_2d, dtype=np.float32)

        # Compute coefficients for the simplified radiation boundary
        # Using a first-order approximation:
        #   p_boundary = coeff_a * p_interior + coeff_b * p_prev_boundary
        #
        # For constant reflection coefficient R:
        #   coeff_a = (1 - R) / (1 + R) * (c*dt/dx)
        #   coeff_b = R (simplified storage coefficient)
        #
        # This approximates partial reflection at the boundary

        c = solver.c
        dt = solver.dt
        dx = solver.dx

        if not self._frequency_dependent:
            R = self._reflection_coeff
            # Modified Mur ABC with partial reflection
            # Standard Mur: p_boundary = p_prev + (cdt-dx)/(cdt+dx) * (p_interior - p_boundary)
            # With reflection: we blend absorbed wave with reflected component
            mur_coeff = (c * dt - dx) / (c * dt + dx)

            # Split into transmitted and reflected components
            # transmitted goes through (like ABC), reflected bounces back
            self._coeff_a = (1 - R) * mur_coeff  # Transmitted part
            self._coeff_b = R  # Reflected part
        else:
            # Frequency-dependent mode - use ka-based impedance
            # For now, estimate based on characteristic frequency
            # In practice, this requires more sophisticated filtering
            # Use a mid-band approximation
            k_char = 2 * np.pi * 1000 / c  # ~1kHz characteristic
            a = self._pipe_radius
            ka = k_char * a

            # Radiation impedance: Z_rad = ρc * (ka)² / 4 for ka << 1
            # Reflection coefficient: R = (Z - ρc)/(Z + ρc)
            # where Z = Z_rad for outgoing, ρc for characteristic
            z_ratio = (ka ** 2) / 4
            R = abs((z_ratio - 1) / (z_ratio + 1))
            R = min(R, 0.95)  # Clamp to avoid instability

            mur_coeff = (c * dt - dx) / (c * dt + dx)
            self._coeff_a = (1 - R) * mur_coeff
            self._coeff_b = R

        self._initialized = True

    def apply_velocity(self, solver: FDTDSolver) -> None:
        """Apply radiation impedance to velocity field.

        For partial reflection, we modify the normal velocity at the
        boundary to allow some wave energy to escape while reflecting
        the rest.
        """
        if not self._initialized or self._solver is None:
            return

        # Get the boundary velocity slice
        if self.axis == "x":
            if self.side == "low":
                # vx at x=0 boundary (between cells -1 and 0)
                # For radiation, we allow partial outflow
                # Reduce absorption by scaling the velocity less
                v_boundary = solver.vx[0, :, :]
            else:  # high
                v_boundary = solver.vx[-1, :, :]
        elif self.axis == "y":
            if self.side == "low":
                v_boundary = solver.vy[:, 0, :]
            else:
                v_boundary = solver.vy[:, -1, :]
        else:  # z
            if self.side == "low":
                v_boundary = solver.vz[:, :, 0]
            else:
                v_boundary = solver.vz[:, :, -1]

        # Store for next timestep
        if self._v_prev is not None:
            self._v_prev[:] = v_boundary

    def apply_pressure(self, solver: FDTDSolver) -> None:
        """Apply radiation impedance boundary condition to pressure.

        Uses a modified approach that blends between rigid reflection
        and absorbing boundary:
        - R=1.0: Full reflection (rigid boundary behavior)
        - R=0.0: Full absorption (ABC behavior)
        - R=0.5: Partial reflection, partial absorption

        This allows standing waves to form in open pipes while still
        permitting energy radiation.
        """
        if not self._initialized or self._solver is None:
            return

        p = solver.p
        R = self._coeff_b  # Reflection coefficient

        c = solver.c
        dt = solver.dt
        dx = solver.dx

        # Mur ABC coefficient for outgoing wave absorption
        mur = (c * dt - dx) / (c * dt + dx)

        # Get boundary and interior slices based on axis and side
        if self.axis == "x":
            if self.side == "low":
                p_boundary = p[0, :, :]
                p_interior = p[1, :, :]
            else:  # high
                p_boundary = p[-1, :, :]
                p_interior = p[-2, :, :]
        elif self.axis == "y":
            if self.side == "low":
                p_boundary = p[:, 0, :]
                p_interior = p[:, 1, :]
            else:
                p_boundary = p[:, -1, :]
                p_interior = p[:, -2, :]
        else:  # z
            if self.side == "low":
                p_boundary = p[:, :, 0]
                p_interior = p[:, :, 1]
            else:
                p_boundary = p[:, :, -1]
                p_interior = p[:, :, -2]

        # Compute the two extreme cases:
        # 1. ABC (absorbing): what Mur ABC would produce
        # 2. Rigid (reflecting): boundary = interior (perfect reflection)
        #
        # For Mur ABC: p_new = p_prev_interior + mur * (p_interior - p_prev_boundary)
        # Simplified: we use the stored previous interior value

        # ABC component - absorbs outgoing wave
        abc_value = self._p_prev + mur * (p_interior - p_boundary)

        # Rigid component - reflects wave back
        # For a rigid boundary, pressure at boundary mirrors interior
        # This is approximated by just using the interior value
        rigid_value = p_interior

        # Blend between absorbing and reflecting based on R
        # R=1: fully rigid (rigid_value)
        # R=0: fully absorbing (abc_value)
        p_boundary[:] = R * rigid_value + (1 - R) * abc_value

        # Store current interior for next iteration
        self._p_prev[:] = p_interior

    def reset(self) -> None:
        """Reset boundary state."""
        if self._p_prev is not None:
            self._p_prev.fill(0)
        if self._v_prev is not None:
            self._v_prev.fill(0)

    @property
    def reflection_coefficient(self) -> float:
        """Get the effective reflection coefficient."""
        return self._coeff_b

    @property
    def is_initialized(self) -> bool:
        """Check if boundary has been initialized."""
        return self._initialized
