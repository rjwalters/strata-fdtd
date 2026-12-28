# Electromagnetic Examples

The same Yee-grid machinery the acoustic solver uses (staggered fields, CPML
absorbing layers, pole-based materials) also solves Maxwell's equations. The
`strata_fdtd.em` package runs it in 1D, 2D and 3D; these two examples are the
1D acceptance checks against analytic plane-wave solutions.

Run them from the repository root:

```bash
python examples/em/plane_wave_1d.py
python examples/em/dielectric_slab.py
```

## `plane_wave_1d.py` - Free-space propagation

A current sheet on a `(800, 1, 1)` grid launches a 10 GHz pulse. In 1D the
wave is the source waveform travelling at `c` without changing shape, with
`|E| / |H| = 377 ohm`. The example prints the measured and analytic peaks, the
RMS shape error over the pulse, the wave impedance from the probe's `E` and
`H`, and the speed from the delay between two probes.

Typical output (40 cells per wavelength): shape error under 1%, impedance
`376.73 ohm` (exact for the scheme), speed `0.9993 c`.

## `dielectric_slab.py` - Fresnel coefficients

Two runs of the same pulse, with and without a slab of `eps_r = 4`: the
difference at a probe before the slab is the reflected wave and the field at a
probe behind it the transmitted wave. The ratios of their spectra to the
reference run give `r(w)` and `t(w)`, which `measure_slab` refers to the two
faces of the slab. They are printed against Fresnel's single-interface
coefficients and the Airy formula for the slab.

Typical output (40 cells per wavelength, 5 to 10 GHz): `|r|` within 0.014 and
`|t|` within 0.003 of the Airy formula, with `|r|^2 + |t|^2 = 1`.

## Going further

- `ElectricDipole` on a `(n, n, 1)` grid is a line current: a 2D TMz or TEz
  cylindrical wave, absorbed by `EMPML` on all sides.
- `Dielectric(eps_r, mu_r, sigma, poles=...)` takes `DebyePole` and
  `LorentzPole` susceptibilities; the solver integrates them with the same
  trapezoidal auxiliary equations as the acoustic materials.
- A closed grid is a conducting box: the examples in `tests/test_em.py`
  check its resonance frequencies against `c / 2 sqrt((m/Lx)^2 + ...)`.
