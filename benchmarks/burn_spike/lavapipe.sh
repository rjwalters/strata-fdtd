#!/usr/bin/env bash
# Provides a software Vulkan ICD (Mesa lavapipe) without root, for hosts that have the Vulkan
# loader but no driver (CI boxes, GPU-less workers). Extracts the distro's mesa-vulkan-drivers
# .deb into a scratch directory and exports the env vars wgpu needs.
#
# Usage:  source ./lavapipe.sh [scratch-dir]
# Timings on lavapipe are CPU-rasteriser numbers and must not be reported as GPU results.
set -euo pipefail

DIR="${1:-${CARGO_TARGET_DIR:-$PWD/../../../target}/lavapipe}"
if [[ ! -f "$DIR/root/usr/share/vulkan/icd.d/lvp_icd.json" ]]; then
    mkdir -p "$DIR/deb"
    (cd "$DIR/deb" && apt-get download mesa-vulkan-drivers)
    dpkg -x "$DIR"/deb/mesa-vulkan-drivers_*.deb "$DIR/root"
fi
export VK_ICD_FILENAMES="$DIR/root/usr/share/vulkan/icd.d/lvp_icd.json"
export LD_LIBRARY_PATH="$DIR/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BURN_SPIKE_SOFTWARE_VULKAN=1
echo "lavapipe ICD: $VK_ICD_FILENAMES" >&2
