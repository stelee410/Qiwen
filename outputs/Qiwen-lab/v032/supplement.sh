#!/bin/bash
# Run only after main scoring so the exploratory path cannot change the main gate.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
base=${1:-run01}
out=$(mktemp -d ./extra.XXXXXXXX)
echo "$out"
cp "$base"/{allocation,calibration,ref,live1}.json "$out/"
if [[ ! -f adaptive.dylib ]]; then bash build.sh; fi
cp adaptive.dylib ../v031/ahead.dylib "$out/"
"$py" ../v031/clone.py "$V32_PACK"
trap 'rm -f "$V32_PACK"' EXIT
"$py" -u overlap.py "$out/overlap.json" online trial | tee "$out/overlap.log"
"$py" check_overlap.py "$out"
