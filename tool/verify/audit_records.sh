#!/usr/bin/env bash
set -euo pipefail
if [ -z "${ABC_BIN:-}" ]; then
  if command -v yosys-abc >/dev/null 2>&1; then
    ABC_BIN="$(command -v yosys-abc)"
  elif command -v abc >/dev/null 2>&1; then
    ABC_BIN="$(command -v abc)"
  elif [ -x "/Users/agent/oss-cad-suite/bin/yosys-abc" ]; then
    ABC_BIN="/Users/agent/oss-cad-suite/bin/yosys-abc"
  else
    echo "ERROR: Could not find yosys-abc or abc on PATH. Set ABC_BIN=/path/to/yosys-abc." >&2
    exit 1
  fi
fi
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$REPO_ROOT/results/certified_records"
echo "Auditing all certified LUT-6 BLIF records in $DIR with $ABC_BIN..."
for blif in "$DIR"/*.blif; do
  printf "%-44s : " "$(basename "$blif")"
  "$ABC_BIN" -c "read_blif $blif; &get -m; &ps" 2>&1 | awk "/lut =/ {print; found=1} END {if (!found) print \"ERROR\"}"
done
