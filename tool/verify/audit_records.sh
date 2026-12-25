#!/usr/bin/env bash
set -euo pipefail
ABC_BIN="${ABC_BIN:-/Users/agent/oss-cad-suite/bin/yosys-abc}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$REPO_ROOT/results/certified_records"
echo "Auditing all certified LUT-6 BLIF records in $DIR with $ABC_BIN..."
for blif in "$DIR"/*.blif; do
  printf "%-44s : " "$(basename "$blif")"
  "$ABC_BIN" -c "read_blif $blif; &get -m; &ps" 2>&1 | awk "/lut =/ {print; found=1} END {if (!found) print \"ERROR\"}"
done
