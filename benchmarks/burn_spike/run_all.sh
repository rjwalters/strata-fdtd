#!/usr/bin/env bash
# Runs the whole Burn spike on this host and writes results/ files.
#
#   THREADS=2 STEPS=20 REPEAT=3 SIZES=50,100,200 ./run_all.sh
#
# Env:
#   THREADS       core budget for every backend (OpenMP, torch CPU, rayon)   [2]
#   STEPS/REPEAT  timed steps per run and runs per config (best is reported) [20 / 3]
#   SIZES         comma list of cube sizes                                    [50,100,200]
#   WGPU_DEVICE   DiscreteGpu(0) | IntegratedGpu(0) | Cpu | DefaultDevice    [DefaultDevice]
#   JOBS          cargo -j                                                   [2]
#   PYTHON        interpreter with strata-fdtd[native], torch, numpy         [.venv/bin/python]
set -euo pipefail
cd "$(dirname "$0")"

THREADS=${THREADS:-2}
STEPS=${STEPS:-20}
REPEAT=${REPEAT:-3}
SIZES=${SIZES:-50,100,200}
WGPU_DEVICE=${WGPU_DEVICE:-DefaultDevice}
JOBS=${JOBS:-2}
PYTHON=${PYTHON:-.venv/bin/python}
OUT=${OUT:-results}
mkdir -p "$OUT"

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/../../../target}"
export RAYON_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
BIN="$CARGO_TARGET_DIR/release/burn-spike"

FEATURES=wgpu
# CUDA needs the toolkit at build time; opt in explicitly.
[[ "${BURN_SPIKE_CUDA:-0}" == "1" ]] && FEATURES="$FEATURES,cuda"
cargo build --release -j "$JOBS" --features "$FEATURES"

# No Vulkan driver on this Linux box? Fall back to the software ICD so the wgpu path still
# gets exercised (correctness + kernel inventory only; see lavapipe.sh).
if [[ "$(uname)" == "Linux" && -z "${VK_ICD_FILENAMES:-}" ]] \
   && ! ls /usr/share/vulkan/icd.d/*.json >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source ./lavapipe.sh
fi

log() { echo "# $*" >&2; }

{
    if [[ -r /proc/loadavg ]]; then
        echo "# load average before: $(cut -d' ' -f1-3 /proc/loadavg)"
    fi
    echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ) threads=$THREADS steps=$STEPS repeat=$REPEAT sizes=$SIZES"
    echo "# $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs) | $(uname -s -r)"
    echo "# software Vulkan (lavapipe): ${BURN_SPIKE_SOFTWARE_VULKAN:-0}"
    echo
    log "burn ndarray bench"
    "$BIN" bench --backend ndarray --sizes "$SIZES" --steps "$STEPS" --repeat "$REPEAT" \
        --json "$OUT/burn_ndarray.jsonl" 2>/dev/null
    echo
    log "burn wgpu bench"
    "$BIN" bench --backend wgpu --device "$WGPU_DEVICE" --sizes "$SIZES" --steps "$STEPS" --repeat "$REPEAT" \
        --json "$OUT/burn_wgpu.jsonl" 2>/dev/null
    echo
    log "python baselines"
    "$PYTHON" baseline.py --sizes "$SIZES" --steps "$STEPS" --repeat "$REPEAT" --threads "$THREADS" \
        --json "$OUT/baseline.jsonl"
    echo
    if [[ -r /proc/loadavg ]]; then
        echo "# load average after: $(cut -d' ' -f1-3 /proc/loadavg)"
    fi
    echo
    echo "## Merged (best of $REPEAT, $THREADS threads)"
    echo
    TABLE_ARGS=()
    [[ "${BURN_SPIKE_SOFTWARE_VULKAN:-0}" == "1" ]] && TABLE_ARGS+=(--software-vulkan)
    # Flags must precede --table: it is a positional list.
    "$PYTHON" baseline.py "${TABLE_ARGS[@]}" --table \
        "$OUT/baseline.jsonl" "$OUT/burn_ndarray.jsonl" "$OUT/burn_wgpu.jsonl"
} | tee "$OUT/comparison.md"

log "thread scaling and fixed per-step overhead"
{
    echo "# Thread scaling at 100^3 (10 steps, best of $REPEAT): does the backend use more cores?"
    for t in 1 2 4; do
        echo "## threads=$t"
        RAYON_NUM_THREADS=$t "$BIN" bench --backend ndarray --sizes 100 --steps 10 --repeat "$REPEAT" \
            --variants padded 2>/dev/null
        OMP_NUM_THREADS=$t "$PYTHON" baseline.py --sizes 100 --steps 10 --repeat "$REPEAT" --threads $t \
            --skip numpy 2>/dev/null
    done
    echo
    echo "# Fixed per-step overhead at 8^3 (200 steps): dispatch cost with the grid out of the picture"
    RAYON_NUM_THREADS=$THREADS "$BIN" bench --backend ndarray --sizes 8 --steps 200 2>/dev/null
    OMP_NUM_THREADS=$THREADS "$PYTHON" baseline.py --sizes 8 --steps 200 --threads "$THREADS" 2>/dev/null
} > "$OUT/scaling.txt"
log "tensor-IR listing"
"$BIN" ir --sizes 200 --dump-ops > "$OUT/ir_ops_200.txt" 2>/dev/null
log "fusion report (wgpu)"
"$BIN" fusion --backend wgpu --device "$WGPU_DEVICE" --sizes 32 --steps 10 --dump-ops \
    > "$OUT/fusion_wgpu_32.txt" 2>/dev/null
log "correctness"
{
    echo "# burn-spike selftest (ndarray): Burn vs scalar reference"
    "$BIN" selftest --checksum --sizes 13x7x9,8,32,48 --steps 10 2>/dev/null
    echo
    echo "# burn-spike selftest (wgpu): Burn vs scalar reference"
    "$BIN" selftest --backend wgpu --device "$WGPU_DEVICE" --checksum --sizes 13x7x9,8,32,48 --steps 10 2>/dev/null
    echo
    echo "# baseline.py --checksum: native C++ kernels on the same field"
    "$PYTHON" baseline.py --checksum --sizes 32,48 --steps 10 --threads "$THREADS"
} > "$OUT/selftest.txt"
log "done: $OUT/"
