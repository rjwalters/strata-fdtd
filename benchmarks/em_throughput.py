"""Throughput of the electromagnetic solver on cubic grids, NumPy and compiled.

    OMP_NUM_THREADS=2 python benchmarks/em_throughput.py --sizes 50 100 200

Prints a Markdown table of million cell updates per second, with the conducting
walls alone and with a 10-cell absorbing layer on every face. Each figure is the
fastest of ``--repeats`` timed batches of steps after one untimed step. The
thread count applies to the compiled kernels; the NumPy updates use one thread.
"""

import argparse
import time

import numpy as np

from strata_fdtd.core.solver import get_native_info
from strata_fdtd.em import EMPML, EMFDTDSolver


def throughput(size: int, backend: str, pml: bool, cells_per_batch: float, repeats: int) -> float:
    """Million cell updates per second on a ``size``-cubed grid."""
    solver = EMFDTDSolver(shape=(size,) * 3, resolution=1e-3, backend=backend)
    if pml:
        solver.add_boundary(EMPML(depth=10))
    # Fields that are nonzero everywhere, so that no part of the grid is idle
    rng = np.random.default_rng(0)
    for c in range(3):
        solver.E[c][solver._e_interior[c]] = rng.random(solver.E[c][solver._e_interior[c]].shape)
    solver.D[:] = solver.eps * solver.E
    solver.step()

    steps = max(2, round(cells_per_batch / size**3))
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        solver.run(steps=steps)
        best = min(best, time.perf_counter() - start)
    return size**3 * steps / best / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--cells-per-batch", type=float, default=2e7)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    info = get_native_info()
    if not info["available"]:
        parser.error("the native kernels are not installed")
    print(f"Native threads: {info['num_threads']}\n")
    print("| Cells per side | Boundaries | NumPy (M cells/s) | Native (M cells/s) | Speedup |")
    print("|---|---|---|---|---|")
    for size in args.sizes:
        for pml in (False, True):
            python, native = (
                throughput(size, backend, pml, args.cells_per_batch, args.repeats)
                for backend in ("python", "native")
            )
            label = "PML" if pml else "walls"
            print(
                f"| {size} | {label} | {python:.0f} | {native:.0f} | {native / python:.1f}x |",
                flush=True,
            )


if __name__ == "__main__":
    main()
