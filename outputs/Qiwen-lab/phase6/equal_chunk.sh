#!/bin/bash
# Add matched controls to compact.sh, using three-token prefill for every budget.
set -euo pipefail
cd "$(dirname "$0")"
python_bin=../../../work/follow/.venv/bin/python
for size in 8 12 16;do
    "$python_bin" -Bu bench.py "compact/paged$size.json" --tokens 512 --order AB --chunk 3 --budget "$size"
done
"$python_bin" -Bu bench.py compact/sync.json --tokens 512 --order AB --chunk 3 --sync-router
"$python_bin" -B sustained.py --all
