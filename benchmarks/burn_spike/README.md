# Burn spike: the Yee FDTD step as Burn tensor ops

Spike for [#109](https://github.com/2AMLogic/strata-fdtd/issues/109): can
[Burn](https://github.com/tracel-ai/burn) (Rust tensor framework, many GPU backends) replace or
complement the C++/OpenMP and PyTorch backends of strata-fdtd on the 3D acoustic Yee update, and
could it back a `wave-core` crate shared with geode-fem?

**TL;DR — recommendation: (c) Defer.** Burn (0.21) runs the stencil correctly on every backend we
could reach (CPU `ndarray`, `wgpu`→SPIR-V), but on CPU it is roughly 30–60× slower than the
existing C++ kernel and 2–5× slower than NumPy/PyTorch-CPU, because the tensor-IR form of the
step does ~9× the memory traffic of the fused C++ kernel and its CPU elementwise ops are
single-threaded. On the
GPU path the fusion middleware only merges 2-op chains for the natural (PyTorch-shaped)
formulation; a tensor-native rewrite (`padded`) cuts launches from 58 to 28 per step and fuses the
whole divergence into one 9-op kernel. Whether that is competitive with the PyTorch CUDA backend
could not be measured here: **the benchmark host has no GPU** (see [What was not measured](#what-was-not-measured)).

## Layout

| Path | What |
|---|---|
| `Cargo.toml`, `src/yee.rs` | The Yee step written once against an 8-method `StepOps` trait; runs on `Tensor<B, 3>` for any Burn backend, or records an op listing (`OpLog`). Also a scalar reference implementation. |
| `src/main.rs` | Harness: `bench`, `selftest`, `ir` (pre-fusion op/traffic listing), `fusion` (post-fusion kernel inventory via `FusionInspector`). |
| `baseline.py` | C++ (OpenMP) and PyTorch/NumPy baselines driving the *same* kernels the solvers use; merges all results into one table. |
| `run_all.sh`, `lavapipe.sh` | Reproduce everything on a new host; `lavapipe.sh` provides a software Vulkan ICD without root. |
| `results/` | Raw outputs from the host described below (`comparison.md`, `scaling.txt`, `ir_ops_200.txt`, `fusion_wgpu_32.txt`, `selftest.txt`, JSON lines). |

## The kernel

Identical update to `FDTDGPUSolver.step()` (`src/strata_fdtd/core/solver_gpu.py`) and
`fdtd::update_velocity`/`update_pressure` (`src/strata_fdtd/_kernels/src/fdtd_step.cpp`), row-major
`[nx, ny, nz]`, float32, all-air geometry with rigid-face and geometry masks applied exactly as the
PyTorch backend applies them. Three formulations were written to separate "cost of the op-for-op
translation" from "cost of Burn itself":

| Variant | Description | Source-level analogue |
|---|---|---|
| `mirror` | Op-for-op copy of `step()`: separate in-place slice ops for velocities, rigid masks, each boundary plane, geometry mask | PyTorch backend |
| `minimal` | Same slicing, rigid masks folded into the velocity expressions | — |
| `padded` | Ghost velocity planes from zero-padding; each axis difference and the whole divergence are single full-grid expressions, no boundary special-casing | "Tensor-native" rewrite |

### Correctness (`results/selftest.txt`)

* All three Burn variants vs. the scalar Rust reference (non-cubic `13x7x9`, `8³`, 10 steps): max
  relative error ≤ 4.7e-7 (`mirror`/`minimal`, float reordering) and exactly 0 for `padded`, which
  shares the reference's operation order. Enforced by `cargo test`.
* Burn (ndarray) **and** Burn (wgpu → SPIR-V) vs. the shipped C++ kernels on the same deterministic
  field, 10 steps: `sum(p)` agrees to ~1e-7 relative at 32³ and 48³.
* `cargo test` also pins the pre-fusion op counts (67 / 61 / 38) so the IR listing cannot drift.

## Results

Host: Intel Xeon Platinum 8488C (shared dispatch worker, **no GPU, no Vulkan driver**), Ubuntu
24.04, rustc 1.100.0, burn 0.21.0 / cubecl 0.10.0 / wgpu 29, torch 2.16.0+cpu, numpy 2.5.5, C++
kernels built with g++ 13 + OpenMP. Every backend got **2 threads**. All-air grid, `c = 343`,
`ρ = 1.2`, `dx = 1 mm`, CFL 0.5 (the solvers' defaults). Best of 5 timed runs; 20 steps per run.
The host is shared and its 1-minute load average sat between 12 and 30 during the runs, so absolute
numbers move by ±30% between repetitions (two full `run_all.sh` passes are reflected in the ratio
ranges below); the raw files are the single source of truth.

Merged from the JSON lines in `results/` (`baseline.py --table`); `results/comparison.md` is the raw
`run_all.sh` log with load averages:

| impl | grid | variant | ms/step | Mcells/s |
|---|---|---|---:|---:|
| numpy | 50 | - | 3.342 | 37.4 |
| torch-cpu | 50 | - | 2.862 | 43.7 |
| native | 50 | - | 0.193 | 647.5 |
| burn-ndarray | 50 | minimal | 6.407 | 19.5 |
| burn-ndarray | 50 | mirror | 7.553 | 16.6 |
| burn-ndarray | 50 | padded | 5.229 | 23.9 |
| burn-wgpu (lavapipe) | 50 | minimal | 33.894 | 3.7 |
| burn-wgpu (lavapipe) | 50 | mirror | 34.995 | 3.6 |
| burn-wgpu (lavapipe) | 50 | padded | 18.883 | 6.6 |
| numpy | 100 | - | 24.464 | 40.9 |
| torch-cpu | 100 | - | 17.662 | 56.6 |
| native | 100 | - | 1.486 | 673.1 |
| burn-ndarray | 100 | minimal | 54.111 | 18.5 |
| burn-ndarray | 100 | mirror | 65.363 | 15.3 |
| burn-ndarray | 100 | padded | 44.221 | 22.6 |
| burn-wgpu (lavapipe) | 100 | minimal | 71.084 | 14.1 |
| burn-wgpu (lavapipe) | 100 | mirror | 71.656 | 14.0 |
| burn-wgpu (lavapipe) | 100 | padded | 48.156 | 20.8 |
| numpy | 200 | - | 151.390 | 52.8 |
| torch-cpu | 200 | - | 157.744 | 50.7 |
| native | 200 | - | 15.630 | 511.8 |
| burn-ndarray | 200 | minimal | 609.347 | 13.1 |
| burn-ndarray | 200 | mirror | 715.184 | 11.2 |
| burn-ndarray | 200 | padded | 609.100 | 13.1 |
| burn-wgpu (lavapipe) | 200 | minimal | 186.903 | 42.8 |
| burn-wgpu (lavapipe) | 200 | mirror | 248.888 | 32.1 |
| burn-wgpu (lavapipe) | 200 | padded | 234.748 | 34.1 |

Columns are grid cells updated per second (`Mcells/s` = grid size / step time), the metric used in
the top-level README. `burn-wgpu (lavapipe)` rows ran on Mesa's software Vulkan rasteriser (the only
adapter on this host): they show the stack works and how the variants rank, they are **not GPU
numbers**.

Observations:

1. **CPU: Burn-ndarray is ~30–60× slower than the C++ kernel** at equal thread count (27–39× for
   `padded`, 39–58× for `mirror` across the two passes), and 2–5× slower than NumPy and PyTorch-CPU.
2. **Burn's CPU elementwise ops barely use more threads** (`results/scaling.txt`). With
   `RAYON_NUM_THREADS=1/2/4`, the 100³ `padded` step takes 55.4 / 49.7 / 47.7 ms (−14%, within the
   run-to-run noise on this host), while the C++ kernel goes 2.36 → 1.30 → 1.09 ms (−54%) and torch
   18.3 → 13.8 → 11.5 ms (−37%). In burn-ndarray 0.21 rayon is used only by matmul, conv, pooling
   and interpolation; `add`/`sub`/`mul`/`slice_assign`/`pad` are single-threaded `Zip` loops.
3. **Fixed per-step overhead is small on CPU** (8³ grid, 200 steps, `results/scaling.txt`):
   `mirror` 52 µs (67 ops, ≈0.8 µs/op), `padded` 28 µs, NumPy 44 µs, torch 154 µs, native 21 µs.
   The CPU gap is memory traffic and threads, not dispatch.
4. **Burn-ndarray degrades with grid size** (23.9 → 22.6 → 13.1 Mcells/s for `padded` from 50³
   to 200³, −45%) while torch (44 → 57 → 51) and the C++ kernel (648 → 673 → 512) hold up far
   better: the unfused formulation streams ~9× more bytes than the fused kernel and stops fitting
   in cache. (A single-sample run taken while the host was saturated showed NumPy at 10 Mcells/s for
   200³; with best-of-5 it is 53, which is why every number here is a minimum over 5 runs.)

## Tensor-IR overhead and kernel fusion

### Before fusion — what the step looks like at the backend boundary (`burn-spike ir`)

The step is executed against `OpLog`, which records every op the real code emits, with the bytes
each op reads and writes (`results/ir_ops_200.txt`). "Ideal" is a fused two-pass step: read `p`
once, read+write the three velocities, read them back, write `p` (32 B/cell).

| Variant | Ops / step | of which views | Unfused traffic / step (200³) | vs. ideal |
|---|---:|---:|---:|---:|
| `mirror` | 67 | 27 | 2372 MiB | 9.7× |
| `minimal` | 61 | 24 | 2190 MiB | 9.0× |
| `padded`  | 38 | 12 | 2069 MiB | 8.5× |
| C++ `fdtd_step` | 2 passes | — | 244 MiB | 1.0× |

Every intermediate (`p[1:] - p[:-1]`, `* coeff`, `+ vx`, …) is a full temporary. On a CPU backend
with no fusion this is literally what executes, which is where the ~30–60× comes from. Note that
`padded` barely reduces *unfused* traffic (its temporaries are full-grid); its win is fusion.

### After fusion — what cubecl actually launches (`burn-spike fusion`, wgpu/SPIR-V path)

Burn's `FusionInspector` reports every execution plan. Steady state per step, 32³
(`results/fusion_wgpu_32.txt`):

| Variant | IR ops | Backend launches | Slice views/copies | Fused kernels | Largest fused kernel |
|---|---:|---:|---:|---:|---|
| `mirror` | 67 | **58** | 27 | 10 | 2 ops |
| `minimal` | 61 | **49** | 24 | 13 | 2 ops |
| `padded`  | 41 | **28** | 12 | 7 | **9 ops** (`Sub×3, Add×2, MulScalar, Add, Mul`) |

* Only the `ElementWise` fuser fires. It merges adjacent elementwise pairs such as
  `Sub → MulScalar` and `Add → Mul`, but `SliceAssign` (and `Pad`, which lowers to `Full` +
  `SliceAssign`) breaks the chain, so the PyTorch-shaped step stays at ~58 launches. For a
  bandwidth-bound stencil that is 58 kernel launches where the C++ kernel needs 2 passes.
* `padded` lets the fuser see the whole divergence as one expression and emits it as a single
  9-op kernel; the three velocity updates become 3 × (`Slice`×2, fused `Sub, MulScalar`, `Slice`,
  fused `Add, Mul`, `SliceAssign`).
* `slice` is a view on cubecl only while its byte offsets are multiples of the device alignment
  (`burn-cubecl/src/kernel/index/slice.rs`); the k-axis boundary slices (`[..., :-1]`, `[..., :1]`)
  are not, and become copy kernels (`SliceKernel` appears in the compile log).
* **Fusion is a cargo feature.** With `burn = { default-features = false }` and no `fusion`
  feature, `Wgpu` is the bare `CubeBackend`: every op compiled to its own primitive kernel and no
  fused kernel appeared in the cubecl log (first build of this spike; `Cargo.toml` now requests
  `burn/fusion` + `burn/autotune` explicitly). A lean build silently loses all fusion.
* `slice_assign` consumes `self`, so a step mutates state via `field = field.clone().slice_assign(..)`.
  The clones are handle clones, but on cubecl `slice_assign` copies the whole tensor before writing
  the slice (`burn-cubecl/src/kernel/index/slice_assign.rs`): every in-place update in the
  PyTorch formulation is a full-grid copy plus a patch. On `ndarray` it is in-place when the
  handle is uniquely owned.

## What was not measured

* **No CUDA and no real GPU.** The host has no NVIDIA driver and no Vulkan ICD; CUDA (burn-cuda)
  could not be built or run, and the wgpu path ran on lavapipe (CPU). The GPU comparison the issue
  asks for — Burn vs. the PyTorch CUDA backend at 50³/100³/200³ — is still open. The harness is
  ready for it:

  ```bash
  cd benchmarks/burn_spike
  BURN_SPIKE_CUDA=1 WGPU_DEVICE=DiscreteGpu(0) THREADS=8 ./run_all.sh   # Linux + NVIDIA
  WGPU_DEVICE=DefaultDevice ./run_all.sh                                  # macOS (Metal via cubecl-msl)
  ```

  Expected shape of the answer, from the inventory above: `mirror`/`minimal` will pay ~50–58
  launches per step, which is likely to dominate at 50³ on a discrete GPU; `padded` pays 28 with
  one 9-op fused kernel and is the formulation to benchmark against PyTorch's eager step (which
  issues the same 67 ops as `mirror`).
* Autotune was enabled on the wgpu path but not studied separately.
* Materials, PML, sources and probes are out of scope: this is the bare update step only, same
  scope as `benchmarks/profile_fdtd.py --benchmark`.

## Recommendation

**(c) Defer**, with a concrete path to re-evaluate — proposed in
[#137](https://github.com/2AMLogic/strata-fdtd/issues/137):

1. Burn's CPU backend is not a candidate for the native path (single-threaded elementwise ops,
   ~9× traffic). The C++ kernels stay.
2. The GPU question is open and cheap to answer with `run_all.sh` on one CUDA box and one Apple
   Silicon box: measure `padded` against `torch.cuda` before deciding anything about a shared
   `wave-core` crate. If Burn lands within ~1.5× of PyTorch on the `padded` formulation, the
   "Share crate" option becomes worth a real design; if it is ≥3× slower, Burn's fusion story
   needs to improve for dense stencils before it is worth revisiting.
3. Two upstream findings worth raising with the Burn/cubecl maintainers: elementwise ops on
   `ndarray` do not use rayon, and `SliceAssign`/`Pad` block the `ElementWise` fuser on
   slice-update patterns that are the natural way to express staggered-grid stencils.

## Reproducing

```bash
cd benchmarks/burn_spike
cargo build --release --features wgpu          # ndarray is always built in
cargo test --release                           # correctness + op-count pins
./../../target/release/burn-spike selftest --checksum --sizes 32 --steps 20
./../../target/release/burn-spike ir --sizes 200 --dump-ops
source ./lavapipe.sh                           # only on a Linux box without a Vulkan driver
./../../target/release/burn-spike fusion --backend wgpu --device Cpu --sizes 32 --steps 10 --dump-ops
./run_all.sh                                   # everything, writes results/
```

`CARGO_TARGET_DIR` defaults to the repo worktree's `target/` in `run_all.sh`; the spike is a
standalone crate and is not part of the Python package build.
