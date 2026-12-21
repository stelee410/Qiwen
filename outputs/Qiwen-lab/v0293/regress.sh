#!/bin/bash
set -eu
cd "$(dirname "$0")/../v0292"
bash regress.sh
source env.sh
"$py" -B -m unittest -v test_292
node check_view.cjs
"$py" - <<'PY'
from diagnostic import calculate
from io292 import read
assert calculate()==read('diagnostic.json')
print("v0292 saved error analysis matched. Historical failures retained.")
PY
