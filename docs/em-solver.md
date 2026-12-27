# Electromagnetic Solver

`strata_fdtd.em` solves Maxwell's equations with the Yee scheme alongside the
acoustic solver. It shares the ideas of the acoustic code: staggered fields,
a convolutional PML, materials built from relaxation and resonance poles with
one auxiliary equation per pole, and the same Gaussian pulse. `E` and `H`
replace pressure and velocity.

## Problem sizes

Fields are stored as arrays of shape `(3, nx, ny, nz)`. An axis one cell wide
carries no derivative, so the same update is a 1D solver on `(nx, 1, 1)`
(`Ez` with `Hy`, or `Ey` with `Hz`) and a 2D solver on `(nx, ny, 1)` (TMz:
`Ez`, `Hx`, `Hy`; TEz: `Ex`, `Ey`, `Hz`; the two do not couple). Without a PML
the outer faces are a perfect conductor.

## Quick start

```python
from strata_fdtd.em import C_0, EMFDTDSolver, EMPML, CurrentSheet, GaussianPulse

f0 = 10e9
dx = C_0 / f0 / 40
solver = EMFDTDSolver(shape=(1200, 1, 1), resolution=dx)
solver.add_boundary(EMPML(depth=10))
solver.add_source(CurrentSheet("z", "x", 20 * dx, GaussianPulse(f0)))
probe = solver.add_probe("probe", (300 * dx,))
solver.run(duration=4.5e-9)
print(probe.E[:, 2])
```

## Timestep

The stability limit is `dt <= sqrt(eps_min mu_min / sum 1/dx^2)`, summed over
the axes wider than one cell, with the smallest permittivity and permeability
on the grid taken separately: at an interface the staggered update pairs one
cell's permittivity with its neighbour's permeability. A grid that is a single
cell on every axis is refused. Set material regions before stepping (or after
`reset()`).

## Sources

A source adds an electric current density `J` to the displacement update, so
it radiates into whatever else is in the grid and never reflects what reaches
it. `CurrentSheet(component, axis, position, waveform)` covers the plane
`axis = position` (uniform, or a Gaussian beam of a given `width`);
`ElectricDipole(component, position, waveform)` sits in one Yee cell and is a
point dipole in 3D, a line current in 2D and a sheet in 1D. The waveform is
any callable of time: `GaussianPulse(frequency, bandwidth)` or
`RampedSine(frequency, ramp)`. Current impressed on the conducting outer faces,
tangential to them, is shorted out.

## Materials

```python
from strata_fdtd.em import DebyePole, Dielectric, LorentzPole

glass = Dielectric("glass", eps_r=2.25)
water = Dielectric("water", eps_r=5.2, poles=(DebyePole(78.4 / 5.2 - 1, 8.27e-12),))
absorber = Dielectric("absorber", eps_r=2.0, sigma=1e-4,
                      poles=(LorentzPole(1.5, 2e9 * 2 * np.pi, 1e8),))
mask = np.zeros(solver.shape, bool)
mask[600:620] = True
solver.set_material(glass, mask)
```

The permittivity is `eps(w) = eps_inf (1 + sum chi(w)) - i sigma / w` with the
poles of the acoustic materials (`chi = dchi / (1 + i w tau)` for Debye,
`dchi w0^2 / (w0^2 - w^2 + i gamma w)` for Lorentz), in the `exp(+i w t)`
convention so a passive medium has a negative imaginary index. The solver
keeps `D = eps_inf E + P` and integrates the poles with the trapezoidal rule,
which keeps a passive pole passive: the timestep depends on `eps_inf` and `mu`
alone. Poles need finite parameters with `delta_chi >= 0`, `tau > 0`,
`omega_0 > 0` and `gamma >= 0`. `Dielectric.refractive_index(w)` gives the analytic index for
comparisons.

## Measuring against theory

`measure_slab(solver, probe_before, probe_after, reference_before,
reference_after, front=..., thickness=...)` turns two runs of one pulse, with
and without a slab, into reflection and transmission spectra referred to the
slab's faces. The interface of the scheme sits half a cell before the first
cell of a medium. `fresnel_coefficients`, `slab_coefficients` and
`numerical_wavenumber` provide the analytic side; for two non-dispersive media
`discrete_fresnel_coefficients` gives what the leapfrog scheme itself
reflects, to a few 1e-4. These three formulas are written in refractive
indices or wavenumbers and hold only between media of equal permeability.

## Checks in the test suite

`tests/test_em.py` verifies: the CFL timestep for 1D, 2D and 3D; a plane wave
as the source waveform at `c` with `E / H = 377 ohm`; PML absorption below
-60 dB in 1D and 2D; Fresnel coefficients of a dielectric half-space against
both Fresnel's formula and the exact scheme; the Airy formula for slabs in 1D
and for both 2D polarisations; conducting, Debye, Lorentz and mixed media
against their complex indices; half-wave resonances of conducting boxes in 1D
and 3D; cylindrical spreading of a line source; and that lossless boxes keep
their energy while dispersive ones only lose it.

## Limits

- Uniform grids and SI units; float64 arrays, about twelve of grid size.
- Pure NumPy, so 3D grids of a few tens of cells per side run in seconds per
  thousand steps; 1D and 2D problems are fast.- No total-field/scattered-field plane-wave source yet, so 3D scattering
  benchmarks (Mie) are future work.
