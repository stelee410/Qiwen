#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=../../../work/follow/.venv/bin/python
mkdir -p sustained
run_bench(){
    local name=$1
    shift
    "$python_bin" -Bu bench.py "sustained/$name.json" --tokens 512 --order AB "$@"
}
run_bench resident
for size in 16 12 8;do
    run_bench "paged$size" --budget "$size"
done
run_bench sync --sync-router
"$python_bin" -B sustained.py
