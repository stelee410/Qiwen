#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=../../../work/follow/.venv/bin/python
"$python_bin" -B test_phase6.py
if [[ ${1:-} != --reuse-pack ]]; then
    "$python_bin" -Bu prepare.py
fi
"$python_bin" -Bu bench.py resident.json
"$python_bin" -Bu bench.py sync.json --sync-router
for size in 8 12 16; do
    "$python_bin" -Bu bench.py "paged$size.json" --budget "$size"
done
"$python_bin" -Bu report.py
