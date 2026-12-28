# Burn spike: the Yee FDTD step as Burn tensor ops

Spike for [#109](https://github.com/2AMLogic/strata-fdtd/issues/109): can
[Burn](https://github.com/tracel-ai/burn) (Rust tensor framework, many GPU backends) replace or
complement the C++/OpenMP and PyTorch backends of strata-fdtd on the 3D acoustic Yee update, and
could it back a `wave-core` crate shared with geode-fem?

**TL;DR — recommendation: (c) Defer.** Burn (0.21) runs the stencil correctly on every backend we
could reach (CPU `ndarray`, `wgpu`→SPIR-V), but on CPU it is roughly 30–60× slower than the
existing C++ kernel and 2–5× slower than NumPy/PyTorch-CPU. The unfused tensor operations model
6.4–7.1× the traffic of a two-pass field update at 200³. Burn's CPU elementwise ops are
single-threaded. On wgpu the fusion planner groups the padded divergence into a single block.
Counting each fused block and each remaining unfused operation gives about 58 entries per step
for the PyTorch-shaped formulation and 28 for `padded`. Physical GPU timings remain open.

## Layout

| Path | What |
|---|---|
| `Cargo.toml`, `src/yee.rs` | The Yee step written once against an 8-method `StepOps` trait; runs on `Tensor<B, 3>` for any Burn backend, or records an op listing (`OpLog`). Also a scalar reference implementation. |
| `src/main.rs` | `bench`, `selftest`, `ir` (pre-fusion ops and modeled traffic), and `fusion` (execution plans from `FusionInspector`). |
| `baseline.py` | C++ (OpenMP) and PyTorch/NumPy baselines driving the *same* kernels the solvers use; merges all results into one table. |
| `run_all.sh`, `lavapipe.sh` | Reproduce everything on a new host; `lavapipe.sh` provides a software Vulkan ICD without root. |
| `results/` | Raw outputs from the host described below (`comparison.md`, `scaling.txt`, `ir_ops_200.txt`, `fusion_wgpu_32.txt`, `selftest.txt`, JSON lines). |

## The kernel

All variants use row-major float32 fields of shape `[nx, ny, nz]`. The Burn, PyTorch, and NumPy
steps apply the rigid-face and geometry masks as in `FDTDGPUSolver.step()`. The native timing
covers only `fdtd::update_velocity` and `update_pressure` (including the geometry mask). It omits
the separate rigid-face pass. Those masks are ones on the benchmark's all-air grid, so the native
baseline produces equivalent fields with fewer memory accesses.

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
* `cargo test` also pins the pre-fusion op counts (67 / 61 / 41) so the IR listing cannot drift.

## Results

Host: Intel Xeon Platinum 8488C (shared dispatch worker, **no GPU, no Vulkan driver**), Ubuntu
24.04, rustc 1.100.0, burn 0.21.0 / cubecl 0.10.0 / wgpu 29, torch 2.16.0+cpu, numpy 2.5.5, C++
kernels built with g++ 13 + OpenMP. OpenMP, Rayon and PyTorch CPU were set to **2 threads**.
All-air grid, `c = 343`,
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
| burn-wgpu (software CPU) | 50 | minimal | 33.894 | 3.7 |
| burn-wgpu (software CPU) | 50 | mirror | 34.995 | 3.6 |
| burn-wgpu (software CPU) | 50 | padded | 18.883 | 6.6 |
| numpy | 100 | - | 24.464 | 40.9 |
| torch-cpu | 100 | - | 17.662 | 56.6 |
| native | 100 | - | 1.486 | 673.1 |
| burn-ndarray | 100 | minimal | 54.111 | 18.5 |
| burn-ndarray | 100 | mirror | 65.363 | 15.3 |
| burn-ndarray | 100 | padded | 44.221 | 22.6 |
| burn-wgpu (software CPU) | 100 | minimal | 71.084 | 14.1 |
| burn-wgpu (software CPU) | 100 | mirror | 71.656 | 14.0 |
| burn-wgpu (software CPU) | 100 | padded | 48.156 | 20.8 |
| numpy | 200 | - | 151.390 | 52.8 |
| torch-cpu | 200 | - | 157.744 | 50.7 |
| native | 200 | - | 15.630 | 511.8 |
| burn-ndarray | 200 | minimal | 609.347 | 13.1 |
| burn-ndarray | 200 | mirror | 715.184 | 11.2 |
| burn-ndarray | 200 | padded | 609.100 | 13.1 |
| burn-wgpu (software CPU) | 200 | minimal | 186.903 | 42.8 |
| burn-wgpu (software CPU) | 200 | mirror | 248.888 | 32.1 |
| burn-wgpu (software CPU) | 200 | padded | 234.748 | 34.1 |

Throughput is millions of grid cells updated per second. The wgpu rows here ran on Mesa's
lavapipe software rasteriser, the only adapter on the benchmark host. New JSON rows record the
adapter type reported by wgpu alongside the requested device. The table uses that type even when
a system-installed software adapter is selected through `DefaultDevice`.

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
   better. The modeled traffic for `padded` is 6.4× the two-pass model at 200³. (A single-sample
   run taken while the host was saturated showed NumPy at 10 Mcells/s for
   200³; with best-of-5 it is 53, which is why every number here is a minimum over 5 runs.)

## Tensor-IR overhead and kernel fusion

### Before fusion — what the step looks like at the backend boundary (`burn-spike ir`)

The step runs against `OpLog`, which counts logical reads and writes for materialized
intermediates and treats slices as views (`results/ir_ops_200.txt`). Constant padding counts as
the two ops Burn lowers it to: a `Full` fill and a `SliceAssign` copy. The two-pass reference model
reads pressure once, reads and writes three velocities, rereads those three velocities in the
pressure pass, and writes pressure. That is (1 + 3 + 3 + 3 + 1) × 4 = **44 B/cell**. It assumes
neighboring cells reuse cached field values within each pass and pressure stays cached across
passes. It excludes masks, reduced boundary work, and write allocation. Both columns are modeled
traffic. Measuring DRAM traffic would require hardware counters.

| Variant | Ops / step | of which views | Modeled traffic / step (200³) | vs. two-pass |
|---|---:|---:|---:|---:|
| `mirror` | 67 | 27 | 2372 MiB | 7.1× |
| `minimal` | 61 | 24 | 2190 MiB | 6.5× |
| `padded`  | 41 | 12 | 2161 MiB | 6.4× |
| Two-pass field model | 2 passes | — | 335.7 MiB | 1.0× |

The padded form saves few logical bytes before fusion because its intermediates span the grid.
Its larger effect is on the operations the planner can group.

### After fusion — the cubecl execution plan (`burn-spike fusion`, wgpu/SPIR-V path)

Burn's `FusionInspector` reports blocks of operations. The table averages ten steps at 32³
and excludes drop-only blocks, so plan ops include the `Drop` handles in mixed blocks. The entry count adds one per fused block and one per unfused
operation. An aligned `Slice` can return a view, and a mixed block can contain a handle
`Drop`. The physical dispatch count requires a device trace. See `results/fusion_wgpu_32.txt`.

| Variant | Plan ops / step | Entries / step | Slice ops / step | Fused blocks / step | Largest fused block |
|---|---:|---:|---:|---:|---|
| `mirror` | 68.0 | 58.0 | 27 | 10.0 | 2 ops |
| `minimal` | 62.0 | 49.0 | 24 | 13.0 | 2 ops |
| `padded`  | 41.9 | 28.0 | 12 | 7.0 | 9 ops including `Drop` |

* Only the `ElementWise` fuser fires. It merges adjacent elementwise pairs such as
  `Sub → MulScalar` and `Add → Mul`, but `SliceAssign` (and `Pad`, which lowers to `Full` +
  `SliceAssign`) breaks the chain.
* The largest `padded` block groups eight arithmetic ops for the divergence and pressure update
  with a final `Drop`. The three velocity updates become 3 × (`Slice`×2, fused `Sub, MulScalar`, `Slice`,
  fused `Add, Mul`, `SliceAssign`).
* `slice` is a view on cubecl only while its byte offsets are multiples of the device alignment
  (`burn-cubecl/src/kernel/index/slice.rs`); the k-axis boundary slices (`[..., :-1]`, `[..., :1]`)
  are not, and become copy kernels (`SliceKernel` appears in the compile log).
* **Fusion is a cargo feature.** With `burn = { default-features = false }` and no `fusion`
  feature, `Wgpu` is the bare `CubeBackend`. The first build of this spike showed no
  fused kernel in the cubecl log (`Cargo.toml` now requests
  `burn/fusion` + `burn/autotune` explicitly). A lean build silently loses all fusion.
* One `SliceAssign` entry can involve a copy. Cubecl reuses mutable, non-overlapping storage and
  otherwise copies the tensor before writing the slice (`burn-cubecl/src/kernel/index/slice_assign.rs`).

## What was not measured

* **Physical GPU performance is still open.** The benchmark host ran wgpu on lavapipe and had
  no NVIDIA driver. The Linux command compares Burn and PyTorch CUDA at 50³/100³/200³.
  The macOS command exercises the wgpu Metal backend.

  ```bash
  cd benchmarks/burn_spike
  BURN_SPIKE_CUDA=1 CUDA_DEVICE=0 WGPU_DEVICE='DiscreteGpu(0)' THREADS=8 ./run_all.sh   # Linux + NVIDIA
  WGPU_DEVICE=DefaultDevice ./run_all.sh                                  # macOS (Metal via cubecl-msl)
  ```

  With CUDA enabled, the script benchmarks and self-tests Burn CUDA, writes `burn_cuda.jsonl`,
  and merges its rows with wgpu and PyTorch. Burn CUDA and PyTorch use the same CUDA ordinal.
  Select the corresponding wgpu adapter separately. Both GPU timers drain the selected device
  before each timed batch and after its last step.
* Autotune was enabled on the wgpu path but not studied separately.
* Materials, PML, sources and probes are out of scope: this is the bare update step only, same
  scope as `benchmarks/profile_fdtd.py --benchmark`.

## Recommendation

**(c) Defer**, with a concrete path to re-evaluate — proposed in
[#137](https://github.com/2AMLogic/strata-fdtd/issues/137):

1. Burn's CPU backend is not a candidate for the native path (single-threaded elementwise ops,
   6.4–7.1× modeled traffic). The C++ kernels stay.
2. Use `run_all.sh` to compare `padded` with `torch.cuda` on an NVIDIA GPU, and collect wgpu
   Metal results on Apple Silicon before deciding on a shared `wave-core` crate.
   If Burn lands within ~1.5× of PyTorch on the `padded` formulation, the
   "Share crate" option becomes worth a real design; if it is ≥3× slower, Burn's fusion story
   needs to improve for dense stencils before it is worth revisiting.
3. Two upstream findings worth raising with the Burn/cubecl maintainers: elementwise ops on
   `ndarray` do not use rayon, and `SliceAssign`/`Pad` block the `ElementWise` fuser on
   slice-update patterns that are the natural way to express staggered-grid stencils.

## Reproducing

```bash
cd benchmarks/burn_spike
export CARGO_TARGET_DIR="$PWD/../../target"
cargo build --release --features wgpu          # ndarray is always built in
cargo test --release                           # correctness + op-count pins
(source ./lavapipe.sh; cargo test --release --features wgpu -- --ignored)   # one-step fusion reports
./../../target/release/burn-spike selftest --checksum --sizes 32 --steps 20
./../../target/release/burn-spike ir --sizes 200 --dump-ops
source ./lavapipe.sh                           # only on a Linux box without a Vulkan driver
./../../target/release/burn-spike fusion --backend wgpu --device Cpu --sizes 32 --steps 10 --dump-ops
./run_all.sh                                   # everything, writes results/
```

`CARGO_TARGET_DIR` defaults to the repo worktree's `target/` in `run_all.sh`; the spike is a
standalone crate and is not part of the Python package build.
