"""Moving-coil driver with two-way coupling to the air.

The cone is a rigid piston: a patch of solid cells whose front and rear faces
move with the voice coil. Each step the solver's own pressure is summed over
those faces and fed back into the equations of the coil:

    Mmd dv/dt = BL i - Rms v - x / Cms + (rear force - front force)
    e         = Re i + Le di/dt + BL v

Radiation load, box stiffness, port resonances and cabinet diffraction therefore
come out of the simulation. They are not put in.

Not modelled: cone break-up, surround resonances, coil semi-inductance and
large-signal effects (BL(x), Cms(x), heating).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from strata_fdtd.core.solver import FDTDSolver

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class DriverParameters:
    """Small-signal parameters in SI units.

    ``Mmd`` is the moving mass WITHOUT air. Data sheets usually give Mms, which
    includes the air load of a baffle; the simulation supplies that load itself,
    so passing Mms here would count it twice. ``from_thiele_small`` converts.

    Attributes:
        Sd: Effective piston area (m^2)
        Mmd: Moving mass without air load (kg)
        Cms: Suspension compliance (m/N)
        Rms: Suspension loss (N s/m)
        BL: Force factor (T m)
        Re: Voice-coil DC resistance (ohm)
        Le: Voice-coil inductance (H)
    """

    Sd: float
    Mmd: float
    Cms: float
    Rms: float
    BL: float
    Re: float
    Le: float = 0.0

    def __post_init__(self) -> None:
        for name in ("Sd", "Mmd", "Cms", "Re"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("Rms", "Le"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must not be negative, got {getattr(self, name)}")

    @property
    def radius(self) -> float:
        """Radius of the equivalent flat piston (m)."""
        return float(np.sqrt(self.Sd / np.pi))

    @staticmethod
    def baffle_air_load(Sd: float, rho: float = 1.2) -> float:
        """Low-frequency air mass on both sides of a piston in an infinite baffle (kg)."""
        return 2 * (8 / 3) * rho * float(np.sqrt(Sd / np.pi)) ** 3

    @classmethod
    def from_thiele_small(
        cls,
        *,
        fs: float,
        Qes: float,
        Qms: float,
        Vas: float,
        Sd: float,
        Re: float,
        Le: float = 0.0,
        rho: float = 1.2,
        c: float = 343.0,
    ) -> DriverParameters:
        """Build from data-sheet values (fs in Hz, Vas in m^3, Sd in m^2).

        Assumes fs and Vas were given for a driver in a large baffle, the usual
        convention, and takes that air load off the moving mass.
        """
        for name, value in (("fs", fs), ("Qes", Qes), ("Qms", Qms), ("Vas", Vas), ("Sd", Sd)):
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        ws = 2 * np.pi * fs
        Cms = Vas / (rho * c**2 * Sd**2)
        Mms = 1 / (ws**2 * Cms)
        Mmd = Mms - cls.baffle_air_load(Sd, rho)
        if Mmd <= 0:
            raise ValueError(
                f"The air load exceeds the moving mass of {Mms * 1e3:.3g} g: check the units of fs, Vas and Sd"
            )
        return cls(
            Sd=Sd, Mmd=float(Mmd), Cms=float(Cms), Rms=float(ws * Mms / Qms),
            BL=float(np.sqrt(ws * Mms * Re / Qes)), Re=Re, Le=Le,
        )


def gaussian_voltage(f_max: float, amplitude: float = 1.0) -> Callable[[float], float]:
    """Smooth voltage pulse with content from DC to ``f_max`` (-20 dB there)."""
    sigma = np.sqrt(2 * np.log(10)) / (2 * np.pi * f_max)
    delay = 5 * sigma
    return lambda t: amplitude * float(np.exp(-0.5 * ((t - delay) / sigma) ** 2))


class CoupledDriver:
    """A driver mounted in a solver. Create it with ``FDTDSolver.add_driver``.

    The piston footprint replaces the wall it sits in, over the wall's full
    thickness, so the enclosure must be given WITHOUT a cut-out. There is then
    no gap for sound to leak through.

    Positive displacement and current move the cone towards ``facing``.
    """

    def __init__(
        self,
        solver: FDTDSolver,
        name: str,
        params: DriverParameters,
        center: tuple[float, float, float],
        axis: str,
        facing: int,
        voltage: Callable[[float], float],
    ):
        if axis not in _AXES:
            raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
        if facing not in (1, -1):
            raise ValueError(f"facing must be 1 or -1, got {facing!r}")
        if not solver.grid.is_uniform:
            raise ValueError("Drivers need a uniform grid")
        self.name, self.params, self.voltage = name, params, voltage
        self.axis, self.facing, self.center = _AXES[axis], facing, center
        self._dt = solver.dt
        self._place(solver)
        self._check_mass(solver)
        self.reset()

    def _place(self, solver: FDTDSolver) -> None:
        a = self.axis
        coords = (solver.grid.x_coords, solver.grid.y_coords, solver.grid.z_coords)
        u_ax, w_ax = (k for k in range(3) if k != a)
        plane = int(np.argmin(np.abs(coords[a] - self.center[a])))
        du = coords[u_ax][:, None] - self.center[u_ax]
        dw = coords[w_ax][None, :] - self.center[w_ax]
        us, ws = np.nonzero(du**2 + dw**2 <= self.params.radius**2)
        if len(us) < 12:
            raise ValueError(
                f"Driver '{self.name}' covers only {len(us)} cells; use a finer grid (12 or more)"
            )
        solid = np.moveaxis(~solver.geometry, a, 0)        # view: [along axis, u, w]
        self.cells = np.zeros(solver.shape, dtype=bool)
        cells = np.moveaxis(self.cells, a, 0)
        n = solid.shape[0]
        lo, hi = np.empty(len(us), int), np.empty(len(us), int)
        for m, (u, w) in enumerate(zip(us, ws, strict=True)):
            first = last = plane
            while first > 0 and solid[first - 1, u, w]:
                first -= 1
            while last < n - 1 and solid[last + 1, u, w]:
                last += 1
            if first == 0 or last == n - 1:
                raise ValueError(f"Driver '{self.name}' has no air on one side")
            cells[first:last + 1, u, w] = True
            lo[m], hi[m] = first, last

        def index(along: NDArray) -> NDArray:
            idx = [None, None, None]
            idx[a], idx[u_ax], idx[w_ax] = along, us, ws
            return np.ravel_multi_index(tuple(idx), solver.shape)

        # Velocity [i] sits on the face between cells i and i+1.
        self._faces = np.concatenate([index(lo - 1), index(hi)])
        self._air_low, self._air_high = index(lo - 1), index(hi + 1)
        # Scale so the staircase disc moves exactly Sd * v of air. Using the same
        # factor for the force keeps the coupling energy-conserving.
        self._scale = self.params.Sd / (len(us) * solver.dx**2)
        self._force_per_pa = self._scale * solver.dx**2

    def _check_mass(self, solver: FDTDSolver) -> None:
        cell_air = solver.rho * self.params.Sd * solver.dx
        if self.params.Mmd < cell_air:
            raise ValueError(
                f"Moving mass {self.params.Mmd * 1e3:.3g} g is below the air in one cell layer "
                f"({cell_air * 1e3:.3g} g), which is unstable; use a finer grid"
            )

    def reset(self) -> None:
        """Return the cone to rest and clear the recordings."""
        self._x = self._v = self._i = 0.0
        self._log: list[tuple[float, float, float, float, float, float]] = []

    def apply(self, solver: FDTDSolver) -> None:
        """Advance the coil by one step and move the piston faces.

        Called between the solver's velocity and pressure updates.
        """
        q, dt = self.params, self._dt
        p = solver.p.ravel()
        push = self._force_per_pa * float(
            p[self._air_low].sum(dtype=np.float64) - p[self._air_high].sum(dtype=np.float64)
        ) * self.facing
        e = float(self.voltage(solver.time))

        # Crank-Nicolson about the pressure's time level, for v and i together:
        #   (Mmd/dt + Rms/2) v+  - BL/2 i+            = rhs_v
        #   BL/2 v+              + (Le/dt + Re/2) i+  = rhs_i
        v, i = self._v, self._i
        m11, m22, k = q.Mmd / dt + q.Rms / 2, q.Le / dt + q.Re / 2, q.BL / 2
        rhs_v = (q.Mmd / dt - q.Rms / 2) * v + k * i - self._x / q.Cms + push
        rhs_i = (q.Le / dt - q.Re / 2) * i - k * v + e
        det = m11 * m22 + k * k
        v1 = (rhs_v * m22 + k * rhs_i) / det
        i1 = (m11 * rhs_i - k * rhs_v) / det

        self._log.append((solver.time, e, (i + i1) / 2, (v + v1) / 2, self._x, push))
        self._v, self._i = v1, i1
        self._x += dt * v1
        field = (solver.vx, solver.vy, solver.vz)[self.axis]
        field.ravel()[self._faces] = self.facing * self._scale * v1

    def record(self) -> dict[str, NDArray[np.floating]]:
        """Time series: ``time``, ``voltage``, ``current``, ``velocity``, ``displacement``, ``air_force``."""
        data = np.array(self._log, dtype=np.float64).reshape(-1, 6).T
        names = ("time", "voltage", "current", "velocity", "displacement", "air_force")
        return dict(zip(names, data, strict=True))

    def spectrum(self, name: str, frequencies: NDArray[np.floating]) -> NDArray[np.complexfloating]:
        """Fourier transform of a recorded series at the given frequencies (Hz)."""
        rec = self.record()
        t, x = rec["time"], rec[name]
        f = np.atleast_1d(np.asarray(frequencies, dtype=float))
        return np.array([np.sum(x * np.exp(-2j * np.pi * fk * t)) for fk in f]) * self._dt

    def impedance(self, frequencies: NDArray[np.floating]) -> NDArray[np.complexfloating]:
        """Electrical impedance at the terminals (ohm).

        Valid where the drive has content and once the response has died away.
        """
        return self.spectrum("voltage", frequencies) / self.spectrum("current", frequencies)
