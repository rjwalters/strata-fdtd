#!/usr/bin/env python3
"""C++ (OpenMP), PyTorch and NumPy Yee-step baselines for the Burn spike.

Times the bare update step of each existing strata-fdtd backend on an all-air grid:

* ``native``: ``_kernels.update_velocity`` + ``_kernels.update_pressure``, the pybind11 kernels
  used by ``FDTDSolver(backend="native")`` (two C++ passes with OpenMP, omitting the rigid-face pass).
* ``torch``: the slice ops of ``FDTDGPUSolver.step()`` without materials/PML/sources, on CUDA
  when available (``--device``) or CPU.
* ``numpy``: the same slice ops in NumPy (the ``backend="python"`` path).

Usage::

    python baseline.py --sizes 50,100,200 --steps 30 --threads 2 --json results/baseline.jsonl
    python baseline.py --checksum --sizes 32 --steps 20      # cross-check against burn-spike
    python baseline.py --table results/*.jsonl   # merged markdown table

Set ``OMP_NUM_THREADS`` / ``torch.set_num_threads`` through ``--threads`` so every backend gets
the same core budget.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial

import numpy as np

REPEAT = 1
C_AIR = 343.0
RHO_AIR = 1.2
DX = 1e-3


def coeffs() -> tuple[np.float32, np.float32]:
    dt = 0.5 * DX / (C_AIR * np.sqrt(3.0))
    return (
        np.float32(-dt / (RHO_AIR * DX)),
        np.float32(-RHO_AIR * C_AIR**2 * dt / DX),
    )


def test_field(shape: tuple[int, int, int]) -> np.ndarray:
    """Same deterministic field as ``yee::test_field`` in the Rust spike."""
    i, j, k = np.indices(shape)
    return (
        ((i * 7 + j * 13 + k * 3) % 11).astype(np.float32) / np.float32(11.0) - np.float32(0.5)
    ).astype(np.float32)


# --------------------------------------------------------------------------------------
# numpy / torch step: op-for-op copy of FDTDGPUSolver.step() (solver_gpu.py:682-722)
# --------------------------------------------------------------------------------------


def step_arrays(xp, p, vx, vy, vz, rigid_x, rigid_y, rigid_z, geometry, coeff_v, coeff_p):
    vx[:-1, :, :] += coeff_v * (p[1:, :, :] - p[:-1, :, :])
    vy[:, :-1, :] += coeff_v * (p[:, 1:, :] - p[:, :-1, :])
    vz[:, :, :-1] += coeff_v * (p[:, :, 1:] - p[:, :, :-1])

    vx[:-1, :, :] *= rigid_x
    vy[:, :-1, :] *= rigid_y
    vz[:, :, :-1] *= rigid_z

    p[0, :, :] += coeff_p * vx[0, :, :]
    p[1:, :, :] += coeff_p * (vx[1:, :, :] - vx[:-1, :, :])
    p[:, 0, :] += coeff_p * vy[:, 0, :]
    p[:, 1:, :] += coeff_p * (vy[:, 1:, :] - vy[:, :-1, :])
    p[:, :, 0] += coeff_p * vz[:, :, 0]
    p[:, :, 1:] += coeff_p * (vz[:, :, 1:] - vz[:, :, :-1])

    p *= geometry


def make_arrays(xp, shape, device=None):
    kwargs = {} if device is None else {"device": device}
    dtype = xp.float32
    nx, ny, nz = shape
    fields = [xp.zeros(shape, dtype=dtype, **kwargs) for _ in range(4)]
    masks = [
        xp.ones((nx - 1, ny, nz), dtype=dtype, **kwargs),
        xp.ones((nx, ny - 1, nz), dtype=dtype, **kwargs),
        xp.ones((nx, ny, nz - 1), dtype=dtype, **kwargs),
        xp.ones(shape, dtype=dtype, **kwargs),
    ]
    return fields, masks


# --------------------------------------------------------------------------------------
# native C++ step: the two pybind kernels behind FDTDSolver(backend="native")
# --------------------------------------------------------------------------------------


def native_step(kernels, p, vx, vy, vz, geometry, coeff_v, coeff_p):
    kernels.update_velocity(p, vx, vy, vz, coeff_v)
    kernels.update_pressure(p, vx, vy, vz, geometry, coeff_p)


def timeit(fn, steps: int, warmup: int, repeat: int = 1, synchronize=None) -> float:
    """Best of `repeat` timed runs; the minimum is the least noise-contaminated estimate."""
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(max(1, repeat)):
        if synchronize:
            synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            fn()
        if synchronize:
            synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def run_numpy(shape, steps, warmup, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    fields, masks = make_arrays(np, shape)
    coeff_v, coeff_p = coeffs()

    def step():
        step_arrays(np, *fields, *masks, coeff_v, coeff_p)

    return timeit(step, steps, warmup, REPEAT)


def run_torch(shape, steps, warmup, threads, device_name):
    import torch

    torch.set_num_threads(threads)
    device = torch.device(device_name)
    fields, masks = make_arrays(torch, shape, device)
    coeff_v, coeff_p = coeffs()

    def step():
        step_arrays(torch, *fields, *masks, coeff_v, coeff_p)

    synchronize = None
    if device.type == "cuda":
        synchronize = partial(torch.cuda.synchronize, device)
    elif device.type == "mps":
        synchronize = torch.mps.synchronize
    return timeit(step, steps, warmup, REPEAT, synchronize), device


def run_native(shape, steps, warmup, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from strata_fdtd import _kernels as kernels

    kernels.set_num_threads(threads)
    fields, _ = make_arrays(np, shape)
    p, vx, vy, vz = fields
    geometry = np.ones(shape, dtype=bool)
    coeff_v, coeff_p = coeffs()

    def step():
        native_step(kernels, p, vx, vy, vz, geometry, coeff_v, coeff_p)

    return timeit(step, steps, warmup, REPEAT), kernels


def native_checksum(shape, steps, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from strata_fdtd import _kernels as kernels

    kernels.set_num_threads(threads)
    p = test_field(shape)
    vx, vy, vz = (np.zeros(shape, dtype=np.float32) for _ in range(3))
    geometry = np.ones(shape, dtype=bool)
    coeff_v, coeff_p = coeffs()
    for _ in range(steps):
        native_step(kernels, p, vx, vy, vz, geometry, coeff_v, coeff_p)
    return p, vx


def merge_tables(paths, legacy_software_vulkan=False):
    rows = []
    for path in paths:
        with open(path) as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    order = {
        "numpy": 0,
        "torch-cpu": 1,
        "torch-cuda": 2,
        "native": 3,
        "burn-ndarray": 4,
        "burn-wgpu": 5,
        "burn-cuda": 6,
    }

    def key(r):
        impl = r["impl"].split(" ")[0]
        return (int(r["grid"].split("x")[0]), order.get(impl, 9), r.get("variant", ""))

    def label(r):
        impl = r["impl"]
        if impl == "burn-wgpu":
            adapter_type = r.get("adapter_type")
            if adapter_type == "Cpu":
                return f"{impl} (software CPU)"
            if adapter_type is None and legacy_software_vulkan:
                return f"{impl} (lavapipe)"
            return f"{impl} ({adapter_type or 'unknown adapter'})"
        return impl

    rows.sort(key=key)
    print("| impl | grid | variant | ms/step | Mcells/s |")
    print("|---|---|---|---:|---:|")
    for r in rows:
        print(
            f"| {label(r)} | {r['grid']} | {r.get('variant', '-')} | "
            f"{r['ms_per_step']:.3f} | {r['mcells_per_s']:.1f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", default="50,100,200", help="Comma list of cube sizes (n -> n^3)")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2, help="Threads for OpenMP / torch CPU")
    parser.add_argument(
        "--device", default=None, help="torch device (default: cuda if available else cpu)"
    )
    parser.add_argument("--skip", default="", help="Comma list of numpy,torch,native to skip")
    parser.add_argument(
        "--repeat", type=int, default=1, help="Timed runs per config; best is reported"
    )
    parser.add_argument("--json", default=None, help="Write JSON lines results here")
    parser.add_argument("--checksum", action="store_true", help="Print cross-check checksums only")
    parser.add_argument(
        "--table", nargs="*", help="Merge JSON lines files into a markdown table and exit"
    )
    parser.add_argument(
        "--software-vulkan",
        action="store_true",
        help="Mark legacy wgpu rows without an adapter type as lavapipe",
    )
    args = parser.parse_args()
    global REPEAT
    REPEAT = args.repeat

    if args.table is not None:
        merge_tables(args.table, args.software_vulkan)
        return 0

    sizes = [int(s) for s in args.sizes.split(",")]
    skip = set(filter(None, args.skip.split(",")))

    if args.checksum:
        for n in sizes:
            p, vx = native_checksum((n, n, n), args.steps, args.threads)
            print(
                f"native | {n} | steps {args.steps} | sum(p)={np.sum(p, dtype=np.float64):.9e} | "
                f"max|p|={np.max(np.abs(p)):.9e} | max|vx|={np.max(np.abs(vx)):.9e}"
            )
        return 0

    results = []
    for n in sizes:
        shape = (n, n, n)
        if "numpy" not in skip:
            t = run_numpy(shape, args.steps, args.warmup, args.threads)
            results.append(("numpy", n, "-", t))
        if "torch" not in skip:
            device_name = args.device or ("cuda" if _torch_cuda() else "cpu")
            t, device = run_torch(shape, args.steps, args.warmup, args.threads, device_name)
            results.append((f"torch-{device.type}", n, "-", t))
        if "native" not in skip:
            try:
                t, kernels = run_native(shape, args.steps, args.warmup, args.threads)
                results.append(("native", n, "-", t))
            except ImportError as exc:
                print(f"native kernels unavailable ({exc}); skipping", file=sys.stderr)

    print("| impl | grid | variant | ms/step | Mcells/s |")
    print("|---|---|---|---:|---:|")
    json_lines = []
    for impl, n, variant, t in results:
        ms = t * 1e3 / args.steps
        mcells = n**3 * args.steps / t / 1e6
        print(f"| {impl} | {n} | {variant} | {ms:.3f} | {mcells:.1f} |")
        json_lines.append(
            {
                "impl": impl,
                "grid": str(n),
                "variant": variant,
                "ms_per_step": round(ms, 6),
                "mcells_per_s": round(mcells, 3),
            }
        )
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as fh:
            for row in json_lines:
                fh.write(json.dumps(row) + "\n")
    return 0


def _torch_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - torch not installed
        return False


if __name__ == "__main__":
    sys.exit(main())
