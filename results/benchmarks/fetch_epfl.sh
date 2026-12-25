#!/usr/bin/env bash
# Fetch the official EPFL Combinational Benchmark Suite (best_results LUT-6 baselines)
# for independent Stock Berkeley ABC `cec -n` / `&cec` verification against results/certified_records/.
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")" && pwd)/epfl_baselines}"
if [ -d "$DEST/.git" ]; then
  echo "EPFL benchmarks already cloned at $DEST — pulling latest..."
  git -C "$DEST" pull --ff-only
else
  git clone --depth 1 https://github.com/lsils/benchmarks.git "$DEST"
fi
echo "Ready: $DEST/best_results/"
