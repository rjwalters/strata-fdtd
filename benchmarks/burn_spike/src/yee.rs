//! Yee-grid acoustic update step expressed as Burn tensor ops.
//!
//! Mirrors `FDTDGPUSolver.step()` (`src/strata_fdtd/core/solver_gpu.py`) and the native
//! `fdtd::update_velocity` / `fdtd::update_pressure` kernels
//! (`src/strata_fdtd/_kernels/src/fdtd_step.cpp`):
//!
//! ```text
//!   vx[i,j,k] += coeff_v * (p[i+1,j,k] - p[i,j,k])      i < nx-1
//!   vy[i,j,k] += coeff_v * (p[i,j+1,k] - p[i,j,k])      j < ny-1
//!   vz[i,j,k] += coeff_v * (p[i,j,k+1] - p[i,j,k])      k < nz-1
//!   v *= rigid face masks
//!   p[i,j,k]  += coeff_p * (dvx + dvy + dvz)            one-sided, ghost velocity = 0
//!   p *= geometry (air = 1)
//! ```
//!
//! Layout is row-major `[nx, ny, nz]` with `k` contiguous, identical to the NumPy / C++ kernels.
//!
//! The step is written once against the small [`StepOps`] trait so the exact same code can run on
//! a real Burn backend (`Tensor<B, 3>`) or be recorded as an op listing ([`OpLog`]). The listing
//! is what reaches the backend boundary before fusion: one entry per tensor-IR operation.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use burn::prelude::*;
use burn::tensor::{ops::PadMode, Tensor};

pub type Shape3 = [usize; 3];
/// Fully specified slice: one range per axis.
pub type Ranges = [Range<usize>; 3];

#[derive(Clone, Copy, Debug)]
pub struct Coeffs {
    pub coeff_v: f32,
    pub coeff_p: f32,
}

impl Coeffs {
    /// Same derivation as the solvers: `dt = 0.5 * dx / (c * sqrt(3))` (CFL 0.5 in 3D),
    /// `coeff_v = -dt / (rho * dx)`, `coeff_p = -rho * c^2 * dt / dx`.
    pub fn acoustic(c: f32, rho: f32, dx: f32) -> Self {
        let dt = 0.5 * dx / (c * 3.0f32.sqrt());
        Self {
            coeff_v: -dt / (rho * dx),
            coeff_p: -rho * c * c * dt / dx,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Op-for-op mirror of `FDTDGPUSolver.step()`: separate in-place slice ops for the
    /// velocity update, the rigid masks, every boundary plane and the geometry mask.
    Mirror,
    /// Same slicing, but the rigid masks are folded into the velocity expressions.
    Minimal,
    /// Tensor-native: ghost planes come from zero padding, so each axis difference and the
    /// whole divergence are single full-grid expressions with no boundary special-casing.
    Padded,
}

impl Variant {
    pub const ALL: [Variant; 3] = [Variant::Mirror, Variant::Minimal, Variant::Padded];

    pub fn name(self) -> &'static str {
        match self {
            Variant::Mirror => "mirror",
            Variant::Minimal => "minimal",
            Variant::Padded => "padded",
        }
    }

    pub fn parse(s: &str) -> Option<Variant> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// Minimal tensor-op surface needed by the Yee step.
pub trait StepOps: Clone {
    fn shape(&self) -> Shape3;
    /// View of the given sub-range (no data movement).
    fn slice(self, r: Ranges) -> Self;
    /// Copy `v` into the sub-range; returns the updated tensor.
    fn slice_assign(self, r: Ranges, v: Self) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn mul_scalar(self, s: f32) -> Self;
    /// Prepend one zero plane along `axis` (the ghost velocity).
    fn pad_ghost(self, axis: usize) -> Self;
}

impl<B: Backend> StepOps for Tensor<B, 3> {
    fn shape(&self) -> Shape3 {
        let s = self.shape();
        [s[0], s[1], s[2]]
    }
    fn slice(self, r: Ranges) -> Self {
        Tensor::slice(self, r)
    }
    fn slice_assign(self, r: Ranges, v: Self) -> Self {
        Tensor::slice_assign(self, r, v)
    }
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn mul_scalar(self, s: f32) -> Self {
        self.mul_scalar(s)
    }
    fn pad_ghost(self, axis: usize) -> Self {
        let mut pad = [(0usize, 0usize); 3];
        pad[axis] = (1, 0);
        self.pad(pad, PadMode::Constant(0.0))
    }
}

/// One recorded tensor-IR operation.
#[derive(Clone, Debug)]
pub struct Op {
    pub op: &'static str,
    pub out: Shape3,
    pub bytes_read: usize,
    pub bytes_written: usize,
    /// True when the op only produces a view (a strided alias of its input).
    pub is_view: bool,
}

/// [`StepOps`] implementation that records ops instead of executing them.
#[derive(Clone)]
pub struct OpLog {
    shape: Shape3,
    log: Rc<RefCell<Vec<Op>>>,
}

impl OpLog {
    pub fn new(shape: Shape3) -> Self {
        Self {
            shape,
            log: Rc::new(RefCell::new(Vec::new())),
        }
    }

    pub fn take(&self) -> Vec<Op> {
        self.log.borrow_mut().drain(..).collect()
    }

    fn record(
        &self,
        op: &'static str,
        out: Shape3,
        read: usize,
        written: usize,
        is_view: bool,
    ) -> Self {
        self.log.borrow_mut().push(Op {
            op,
            out,
            bytes_read: read,
            bytes_written: written,
            is_view,
        });
        Self {
            shape: out,
            log: self.log.clone(),
        }
    }
}

fn elems(s: Shape3) -> usize {
    s.iter().product()
}

fn sliced(s: Shape3, r: &Ranges) -> Shape3 {
    let mut out = s;
    for (o, r) in out.iter_mut().zip(r.iter()) {
        *o = r.clone().count();
    }
    out
}

impl StepOps for OpLog {
    fn shape(&self) -> Shape3 {
        self.shape
    }
    fn slice(self, r: Ranges) -> Self {
        let out = sliced(self.shape, &r);
        self.record("slice", out, 0, 0, true)
    }
    fn slice_assign(self, _r: Ranges, v: Self) -> Self {
        let n = elems(v.shape) * 4;
        self.record("slice_assign", self.shape, n, n, false)
    }
    fn add(self, _rhs: Self) -> Self {
        let n = elems(self.shape) * 4;
        self.record("add", self.shape, 2 * n, n, false)
    }
    fn sub(self, _rhs: Self) -> Self {
        let n = elems(self.shape) * 4;
        self.record("sub", self.shape, 2 * n, n, false)
    }
    fn mul(self, _rhs: Self) -> Self {
        let n = elems(self.shape) * 4;
        self.record("mul", self.shape, 2 * n, n, false)
    }
    fn mul_scalar(self, _s: f32) -> Self {
        let n = elems(self.shape) * 4;
        self.record("mul_scalar", self.shape, n, n, false)
    }
    fn pad_ghost(self, axis: usize) -> Self {
        let n = elems(self.shape) * 4;
        let mut out = self.shape;
        out[axis] += 1;
        self.record("pad", out, n, n, false)
    }
}

/// Fields and masks of one Yee grid.
#[derive(Clone)]
pub struct YeeState<T: StepOps> {
    pub p: T,
    pub vx: T,
    pub vy: T,
    pub vz: T,
    /// `[nx-1, ny, nz]`, `[nx, ny-1, nz]`, `[nx, ny, nz-1]`: 0 where a face borders a rigid solid.
    pub rigid_x: T,
    pub rigid_y: T,
    pub rigid_z: T,
    /// `[nx, ny, nz]`: 1 for air, 0 for solid.
    pub geometry: T,
}

impl<T: StepOps> YeeState<T> {
    pub fn shape(&self) -> Shape3 {
        self.p.shape()
    }

    pub fn step(&mut self, variant: Variant, c: &Coeffs) {
        match variant {
            Variant::Mirror => self.step_mirror(c),
            Variant::Minimal => self.step_minimal(c),
            Variant::Padded => self.step_padded(c),
        }
    }

    /// `v += coeff_v * (p[i+1] - p[i])` per axis, last plane untouched.
    fn velocity_sliced(&mut self, c: &Coeffs) {
        let [nx, ny, nz] = self.shape();
        let r_x = [0..nx - 1, 0..ny, 0..nz];
        let r_y = [0..nx, 0..ny - 1, 0..nz];
        let r_z = [0..nx, 0..ny, 0..nz - 1];

        let dp = self
            .p
            .clone()
            .slice([1..nx, 0..ny, 0..nz])
            .sub(self.p.clone().slice(r_x.clone()));
        self.vx = self.vx.clone().slice_assign(
            r_x.clone(),
            self.vx
                .clone()
                .slice(r_x.clone())
                .add(dp.mul_scalar(c.coeff_v)),
        );

        let dp = self
            .p
            .clone()
            .slice([0..nx, 1..ny, 0..nz])
            .sub(self.p.clone().slice(r_y.clone()));
        self.vy = self.vy.clone().slice_assign(
            r_y.clone(),
            self.vy
                .clone()
                .slice(r_y.clone())
                .add(dp.mul_scalar(c.coeff_v)),
        );

        let dp = self
            .p
            .clone()
            .slice([0..nx, 0..ny, 1..nz])
            .sub(self.p.clone().slice(r_z.clone()));
        self.vz = self.vz.clone().slice_assign(
            r_z.clone(),
            self.vz
                .clone()
                .slice(r_z.clone())
                .add(dp.mul_scalar(c.coeff_v)),
        );
    }

    /// Pressure update with the i=0 / j=0 / k=0 planes handled separately, exactly like
    /// `FDTDGPUSolver.step()`.
    fn pressure_sliced(&mut self, c: &Coeffs) {
        let [nx, ny, nz] = self.shape();
        let cp = c.coeff_p;

        let r_first = [0..1, 0..ny, 0..nz];
        self.p = self.p.clone().slice_assign(
            r_first.clone(),
            self.p
                .clone()
                .slice(r_first.clone())
                .add(self.vx.clone().slice(r_first.clone()).mul_scalar(cp)),
        );
        let r_rest = [1..nx, 0..ny, 0..nz];
        let dv = self
            .vx
            .clone()
            .slice(r_rest.clone())
            .sub(self.vx.clone().slice([0..nx - 1, 0..ny, 0..nz]));
        self.p = self.p.clone().slice_assign(
            r_rest.clone(),
            self.p.clone().slice(r_rest.clone()).add(dv.mul_scalar(cp)),
        );

        let r_first = [0..nx, 0..1, 0..nz];
        self.p = self.p.clone().slice_assign(
            r_first.clone(),
            self.p
                .clone()
                .slice(r_first.clone())
                .add(self.vy.clone().slice(r_first.clone()).mul_scalar(cp)),
        );
        let r_rest = [0..nx, 1..ny, 0..nz];
        let dv = self
            .vy
            .clone()
            .slice(r_rest.clone())
            .sub(self.vy.clone().slice([0..nx, 0..ny - 1, 0..nz]));
        self.p = self.p.clone().slice_assign(
            r_rest.clone(),
            self.p.clone().slice(r_rest.clone()).add(dv.mul_scalar(cp)),
        );

        let r_first = [0..nx, 0..ny, 0..1];
        self.p = self.p.clone().slice_assign(
            r_first.clone(),
            self.p
                .clone()
                .slice(r_first.clone())
                .add(self.vz.clone().slice(r_first.clone()).mul_scalar(cp)),
        );
        let r_rest = [0..nx, 0..ny, 1..nz];
        let dv = self
            .vz
            .clone()
            .slice(r_rest.clone())
            .sub(self.vz.clone().slice([0..nx, 0..ny, 0..nz - 1]));
        self.p = self.p.clone().slice_assign(
            r_rest.clone(),
            self.p.clone().slice(r_rest.clone()).add(dv.mul_scalar(cp)),
        );
    }

    pub fn step_mirror(&mut self, c: &Coeffs) {
        let [nx, ny, nz] = self.shape();
        self.velocity_sliced(c);

        let r_x = [0..nx - 1, 0..ny, 0..nz];
        let r_y = [0..nx, 0..ny - 1, 0..nz];
        let r_z = [0..nx, 0..ny, 0..nz - 1];
        self.vx = self.vx.clone().slice_assign(
            r_x.clone(),
            self.vx.clone().slice(r_x.clone()).mul(self.rigid_x.clone()),
        );
        self.vy = self.vy.clone().slice_assign(
            r_y.clone(),
            self.vy.clone().slice(r_y.clone()).mul(self.rigid_y.clone()),
        );
        self.vz = self.vz.clone().slice_assign(
            r_z.clone(),
            self.vz.clone().slice(r_z.clone()).mul(self.rigid_z.clone()),
        );

        self.pressure_sliced(c);
        self.p = self.p.clone().mul(self.geometry.clone());
    }

    pub fn step_minimal(&mut self, c: &Coeffs) {
        let [nx, ny, nz] = self.shape();
        let r_x = [0..nx - 1, 0..ny, 0..nz];
        let r_y = [0..nx, 0..ny - 1, 0..nz];
        let r_z = [0..nx, 0..ny, 0..nz - 1];

        let dp = self
            .p
            .clone()
            .slice([1..nx, 0..ny, 0..nz])
            .sub(self.p.clone().slice(r_x.clone()));
        let upd = self
            .vx
            .clone()
            .slice(r_x.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_x.clone());
        self.vx = self.vx.clone().slice_assign(r_x.clone(), upd);

        let dp = self
            .p
            .clone()
            .slice([0..nx, 1..ny, 0..nz])
            .sub(self.p.clone().slice(r_y.clone()));
        let upd = self
            .vy
            .clone()
            .slice(r_y.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_y.clone());
        self.vy = self.vy.clone().slice_assign(r_y.clone(), upd);

        let dp = self
            .p
            .clone()
            .slice([0..nx, 0..ny, 1..nz])
            .sub(self.p.clone().slice(r_z.clone()));
        let upd = self
            .vz
            .clone()
            .slice(r_z.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_z.clone());
        self.vz = self.vz.clone().slice_assign(r_z.clone(), upd);

        self.pressure_sliced(c);
        self.p = self.p.clone().mul(self.geometry.clone());
    }

    pub fn step_padded(&mut self, c: &Coeffs) {
        let [nx, ny, nz] = self.shape();
        let r_x = [0..nx - 1, 0..ny, 0..nz];
        let r_y = [0..nx, 0..ny - 1, 0..nz];
        let r_z = [0..nx, 0..ny, 0..nz - 1];

        let dp = self
            .p
            .clone()
            .slice([1..nx, 0..ny, 0..nz])
            .sub(self.p.clone().slice(r_x.clone()));
        let upd = self
            .vx
            .clone()
            .slice(r_x.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_x.clone());
        self.vx = self.vx.clone().slice_assign(r_x.clone(), upd);

        let dp = self
            .p
            .clone()
            .slice([0..nx, 1..ny, 0..nz])
            .sub(self.p.clone().slice(r_y.clone()));
        let upd = self
            .vy
            .clone()
            .slice(r_y.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_y.clone());
        self.vy = self.vy.clone().slice_assign(r_y.clone(), upd);

        let dp = self
            .p
            .clone()
            .slice([0..nx, 0..ny, 1..nz])
            .sub(self.p.clone().slice(r_z.clone()));
        let upd = self
            .vz
            .clone()
            .slice(r_z.clone())
            .add(dp.mul_scalar(c.coeff_v))
            .mul(self.rigid_z.clone());
        self.vz = self.vz.clone().slice_assign(r_z.clone(), upd);

        // Backward difference along each axis; the ghost velocity before index 0 is zero.
        let full = [0..nx, 0..ny, 0..nz];
        let ghost_x = self.vx.clone().pad_ghost(0).slice(full.clone());
        let ghost_y = self.vy.clone().pad_ghost(1).slice(full.clone());
        let ghost_z = self.vz.clone().pad_ghost(2).slice(full.clone());
        let div = self
            .vx
            .clone()
            .sub(ghost_x)
            .add(self.vy.clone().sub(ghost_y))
            .add(self.vz.clone().sub(ghost_z));
        self.p = self
            .p
            .clone()
            .add(div.mul_scalar(c.coeff_p))
            .mul(self.geometry.clone());
    }
}

/// Scalar reference implementation (independent of Burn), same semantics as the kernels.
///
/// `fields` is `[p, vx, vy, vz]`, `masks` is `[rigid_x, rigid_y, rigid_z, geometry]`, all
/// row-major with the shapes of [`YeeState`].
pub fn step_reference(
    shape: Shape3,
    c: &Coeffs,
    fields: &mut [Vec<f32>; 4],
    masks: &[Vec<f32>; 4],
) {
    let [nx, ny, nz] = shape;
    let [p, vx, vy, vz] = fields;
    let [rigid_x, rigid_y, rigid_z, geometry] = masks;
    let at = |i: usize, j: usize, k: usize| i * ny * nz + j * nz + k;

    for i in 0..nx - 1 {
        for j in 0..ny {
            for k in 0..nz {
                let idx = at(i, j, k);
                vx[idx] += c.coeff_v * (p[at(i + 1, j, k)] - p[idx]);
            }
        }
    }
    for i in 0..nx {
        for j in 0..ny - 1 {
            for k in 0..nz {
                let idx = at(i, j, k);
                vy[idx] += c.coeff_v * (p[at(i, j + 1, k)] - p[idx]);
            }
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz - 1 {
                let idx = at(i, j, k);
                vz[idx] += c.coeff_v * (p[at(i, j, k + 1)] - p[idx]);
            }
        }
    }

    for i in 0..nx - 1 {
        for j in 0..ny {
            for k in 0..nz {
                let idx = at(i, j, k);
                vx[idx] *= rigid_x[idx];
            }
        }
    }
    for i in 0..nx {
        for j in 0..ny - 1 {
            for k in 0..nz {
                let idx = at(i, j, k);
                vy[idx] *= rigid_y[idx];
            }
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz - 1 {
                let idx = at(i, j, k);
                vz[idx] *= rigid_z[idx];
            }
        }
    }

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let idx = at(i, j, k);
                let dx = if i > 0 {
                    vx[idx] - vx[at(i - 1, j, k)]
                } else {
                    vx[idx]
                };
                let dy = if j > 0 {
                    vy[idx] - vy[at(i, j - 1, k)]
                } else {
                    vy[idx]
                };
                let dz = if k > 0 {
                    vz[idx] - vz[at(i, j, k - 1)]
                } else {
                    vz[idx]
                };
                p[idx] = (p[idx] + c.coeff_p * (dx + dy + dz)) * geometry[idx];
            }
        }
    }
}

/// Deterministic, integer-derived test field shared with the Python-side cross-check:
/// `p[i,j,k] = ((i*7 + j*13 + k*3) % 11) / 11 - 0.5` evaluated in f32.
pub fn test_field(shape: Shape3) -> Vec<f32> {
    let [nx, ny, nz] = shape;
    let mut v = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let m = (i * 7 + j * 13 + k * 3) % 11;
                v.push(m as f32 / 11.0f32 - 0.5f32);
            }
        }
    }
    v
}

/// Ideal traffic of a fused two-pass Yee step, in bytes per cell:
/// read p once, read+write the three velocities, read them back, write p.
pub const IDEAL_BYTES_PER_CELL: usize = 32;

/// One recorded step summarised: dispatches and bytes moved before any fusion.
pub struct OpSummary {
    pub dispatches: usize,
    pub views: usize,
    pub bytes: usize,
}

impl OpSummary {
    pub fn of(ops: &[Op]) -> Self {
        Self {
            dispatches: ops.len(),
            views: ops.iter().filter(|o| o.is_view).count(),
            bytes: ops.iter().map(|o| o.bytes_read + o.bytes_written).sum(),
        }
    }
}
