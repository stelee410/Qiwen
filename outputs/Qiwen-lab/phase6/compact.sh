#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=../../../work/follow/.venv/bin/python
mkdir -p compact
for size in 0 4 6;do
    name="paged$size"
    if [[ "$size" == 0 ]];then name=resident;fi
    "$python_bin" -Bu bench.py "compact/$name.json" --tokens 512 --order AB --chunk 3 --budget "$size"
done
"$python_bin" -B sustained.py --compact
