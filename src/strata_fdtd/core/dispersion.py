"""Time-domain update for materials with their own density and bulk modulus.

Inside a material the solver has to satisfy

    rho(w) dv/dt = -grad p        rho(w) = rho_inf (1 + sum chi_i(w))
    dp/dt = -K(w) div v           K(w)   = K_inf (1 + sum chi_j(w))

Every pole becomes a small linear system driven by the local velocity (density
poles, a drag force) or by the local compression (modulus poles, a relaxing part
of the pressure). They are integrated with the trapezoidal rule, which keeps a
passive pole passive: a material can only take energy out of the field, and the
stable timestep depends on rho_inf and K_inf alone.

Passive means a positive ``delta_chi`` for density poles and a negative one for
modulus poles. A pole of the other sign would amplify sound and is refused.

The solvers do their ordinary air update everywhere. ``MaterialUpdater`` then
redoes the faces and cells that belong to a material, starting from the change
the air update made, so it works on any grid and any backend.

A velocity face between two cells sees half of each, so its density is the mean
of the two (two layers in series).
"""

from __future__ import annotations

import numpy as np

try:
    from strata_fdtd import _kernels
except ImportError:
    _kernels = None


def check_passive(material) -> None:
    """Raise ValueError if a material would add energy to the sound field."""
    if material.rho_inf <= 0 or material.K_inf <= 0:
        raise ValueError(f"Material '{material.name}': density and bulk modulus must be positive")
    for pole in material.poles:
        if pole.target == "density" and pole.delta_chi < 0:
            raise ValueError(
                f"Material '{material.name}': density poles need delta_chi >= 0, "
                f"got {pole.delta_chi:g}; it would amplify sound"
            )
        if pole.target == "modulus" and pole.delta_chi > 0:
            raise ValueError(
                f"Material '{material.name}': modulus poles need delta_chi <= 0, "
                f"got {pole.delta_chi:g}; it would amplify sound"
            )
    static = 1 + sum(p.delta_chi for p in material.poles if p.target == "modulus")
    if static <= 0:
        raise ValueError(
            f"Material '{material.name}': modulus poles add up to {static - 1:g}, "
            "which leaves no static stiffness (the sum must stay above -1)"
        )


def _systems(poles, target: str):
    """Poles as systems x' = A x + B u, y = C x + D u with two states each.

    Density: u is velocity, y is drag force / rho_inf. Modulus: u is the rate of
    the lossless pressure change, y is the relaxing part of the pressure.
    Debye poles have one state, so they are packed in pairs.
    """
    single, systems = [], []
    for pole in poles:
        if pole.target != target or pole.delta_chi == 0:
            continue
        chi = pole.delta_chi
        if pole.is_debye:
            rate = 1 / pole.tau
            if target == "density":
                single.append((-rate, rate, -chi * rate, chi * rate))
            else:
                single.append((-rate, -chi, 1.0, 0.0))
        else:
            w, g = pole.omega_0, pole.gamma
            if target == "density":
                A, B = [[-g, -w], [w, 0]], [chi * w * w, 0]
            else:
                A, B = [[0, -w], [w, -g]], [-chi, 0]
            systems.append((np.array(A, float), np.array(B, float), np.array([1.0, 0.0]), 0.0))
    for i in range(0, len(single), 2):
        pair = (single[i : i + 2] + [(-1.0, 0.0, 0.0, 0.0)])[:2]
        a, b, c, d = np.array(pair).T
        systems.append((np.diag(a), b, c, d.sum()))
    return systems


def _trapezoid(system, dt: float):
    """x+ = M x + N u with u constant over the step (its mean value)."""
    A, B, _, _ = system
    eye = np.eye(2)
    inv = np.linalg.inv(eye - dt / 2 * A)
    return inv @ (eye + dt / 2 * A), inv @ (dt * B)


class _Group:
    """Faces or cells that share the same coefficients."""

    def __init__(self, index, M, N, C, gain, drag, is_face):
        self.index = index
        self.M = np.array(M, np.float32).reshape(-1, 2, 2)
        self.N = np.array(N, np.float32).reshape(-1, 2)
        self.C = np.array(C, np.float32).reshape(-1, 2)
        self.gain, self.drag, self.is_face = float(gain), float(drag), is_face
        self.old = self.state = None


def _face_group(index, sides, rho_air, dt):
    """Faces between two cells; ``sides`` holds (rho_inf, poles) of each."""
    rho = sum(r for r, _ in sides) / 2
    parts = [(sides[0][0], sides[0][1])] if sides[0] is sides[1] else [(r / 2, p) for r, p in sides]
    M, N, C, drag = [], [], [], 0.0
    # rho (v+ - v)/dt + force(mean v, x) = -grad p, solved for v+
    scale = dt / (2 * rho)
    for weight, poles in parts:
        for system in _systems(poles, "density"):
            m, n = _trapezoid(system, dt)
            _, _, c, d = system
            M.append(m)
            N.append(n)
            C.append(scale * weight * c @ (m + np.eye(2)) / 2)
            drag += scale * weight * (c @ n / 2 + d)
    return _Group(index, M, N, C, rho_air / (2 * rho), drag, True)


def _cell_group(index, material, K_air, dt):
    ratio = material.K_inf / K_air
    M, N, C = [], [], []
    for system in _systems(material.poles, "modulus"):
        m, n = _trapezoid(system, dt)
        M.append(m)
        N.append(n * ratio / dt)  # driven by the pressure change of the air update
        C.append(system[2])
    static = 1 + sum(p.delta_chi for p in material.poles if p.target == "modulus")
    return _Group(index, M, N, C, ratio * static, 0.0, False)


def stable_timestep(material_id, materials, geometry, rho_air, c_air, spacing) -> float:
    """Largest stable timestep with these materials in place.

    ``spacing`` holds, per axis, 1/cell size and 1/centre distance arrays.
    Row-sum (Gershgorin) bound on the wave operator; equals dx/(c sqrt 3) in air.
    """
    rho = np.full(256, rho_air)
    K = np.full(256, rho_air * c_air**2)
    for i, material in materials.items():
        rho[i], K[i] = material.rho_inf, material.K_inf
    rho = rho[material_id]
    total = np.zeros(material_id.shape)
    for axis, (inv_cell, inv_face) in enumerate(spacing):
        r = np.moveaxis(rho, axis, 0)
        inv_face = np.asarray(inv_face, float)[: len(r) - 1].reshape(-1, 1, 1)
        inv_cell = np.asarray(inv_cell, float).reshape(-1, 1, 1)
        face = 2 * inv_face / ((r[:-1] + r[1:]) / 2)
        t = np.moveaxis(total, axis, 0)
        t[:-1] += face * inv_cell[:-1]
        t[1:] += face * inv_cell[1:]
    rate = (K[material_id] * total)[geometry]
    # 2 * inv_cell above is an upper bound that is exact on uniform grids
    return 2 / np.sqrt(rate.max()) if rate.size and rate.max() > 0 else np.inf


class MaterialUpdater:
    """Replaces the air update by the material's own on its faces and cells.

    Per step: ``begin_velocity(v)``, air velocity update, ``end_velocity(v)``;
    ``begin_pressure(p)``, air pressure update, ``end_pressure(p)``.
    Fields are NumPy arrays, or torch tensors if ``torch`` and ``device`` are
    given; torch fields may have a leading batch axis of length ``batch``.
    """

    def __init__(self, material_id, materials, geometry, rho_air, c_air, dt,
                 native=False, torch=None, device=None, batch=None):
        self._native = native and _kernels is not None
        self._torch = torch
        self._used = {int(i): materials[int(i)] for i in np.unique(material_id) if i}
        self._faces = [[], [], []]
        self._cells = []
        air = (rho_air, [])
        side = {0: air, **{i: (m.rho_inf, m.poles) for i, m in self._used.items()}}
        index = np.arange(material_id.size).reshape(material_id.shape)

        for axis in range(3):
            ids = np.moveaxis(material_id, axis, 0)
            solid = ~np.moveaxis(geometry, axis, 0)
            pair = ids[:-1].astype(np.int32) * 256 + ids[1:]
            pair[solid[:-1] | solid[1:]] = 0
            where = np.moveaxis(index, axis, 0)[:-1]
            for key in np.unique(pair):
                sides = [side[key // 256], side[key % 256]]
                if all(r == rho_air and not _systems(p, "density") for r, p in sides):
                    continue
                self._faces[axis].append(_face_group(np.sort(where[pair == key]), sides, rho_air, dt))
        for i, material in self._used.items():
            group = _cell_group(index[(material_id == i) & geometry], material,
                                rho_air * c_air**2, dt)
            if group.index.size and (group.gain != 1 or len(group.M)):
                self._cells.append(group)

        for group in self.groups:
            shape = (*group.M.shape[:2], *(() if batch is None else (batch,)), group.index.size)
            if torch is None:
                group.old = np.zeros(group.index.size, np.float32)
                group.state = np.zeros(shape, np.float32)
            else:
                group.index = torch.from_numpy(group.index).to(device)
                group.state = torch.zeros(shape, device=device, dtype=torch.float32)

    @property
    def groups(self):
        return [*self._faces[0], *self._faces[1], *self._faces[2], *self._cells]

    def reset(self) -> None:
        for group in self.groups:
            group.state[...] = 0

    def memory_bytes(self) -> int:
        """Size of the auxiliary states."""
        return sum(int(np.prod(group.state.shape)) * 4 for group in self.groups)

    def begin_velocity(self, *velocity) -> None:
        for field, groups in zip(velocity, self._faces, strict=True):
            self._begin(field, groups)

    def end_velocity(self, *velocity) -> None:
        for field, groups in zip(velocity, self._faces, strict=True):
            self._end(field, groups)

    def begin_pressure(self, p) -> None:
        self._begin(p, self._cells)

    def end_pressure(self, p) -> None:
        self._end(p, self._cells)

    def _begin(self, field, groups) -> None:
        for g in groups:
            if self._native:
                _kernels.material_gather(field, g.index, g.old)
            else:
                g.old = self._flat(field)[..., g.index]

    def _flat(self, field):
        return field.reshape(*field.shape[:-3], -1)

    def _end(self, field, groups) -> None:
        for g in groups:
            if self._native:
                _kernels.material_advance(
                    field, g.index, g.old, g.state, g.M, g.N, g.C, g.gain, g.drag, g.is_face)
                continue
            flat = self._flat(field)
            old, state = g.old, g.state
            change = g.gain * (flat[..., g.index] - old)
            if g.is_face:
                for x, c in zip(state, g.C, strict=True):
                    change = change - float(c[0]) * x[0] - float(c[1]) * x[1]
                change = (change - g.drag * old) / (1 + g.drag)
                drive = old + change  # mean velocity over the step
                change = 2 * change
            else:
                drive = flat[..., g.index] - old
            for x, M, N, c in zip(state, g.M.tolist(), g.N.tolist(), g.C.tolist(), strict=True):
                x0 = M[0][0] * x[0] + M[0][1] * x[1] + N[0] * drive
                x1 = M[1][0] * x[0] + M[1][1] * x[1] + N[1] * drive
                if not g.is_face:
                    change = change + c[0] * (x0 - x[0]) + c[1] * (x1 - x[1])
                x[0], x[1] = x0, x1
            flat[..., g.index] = old + change
