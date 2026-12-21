#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
cp ../v031/run01/{calibration,allocation}.json "$out/"
cmp arc100.json ../v030bench/arc100.json
(cd ../v030bench; uv run --offline --isolated --no-project --python "$py" --with duckdb==2.0.1 python dataset_check.py) >"$out/dataset.log"
"$py" ../v030bench/verify_weights.py >"$out/weights.log"
"$py" ../v031/clone.py "$V32_PACK"
