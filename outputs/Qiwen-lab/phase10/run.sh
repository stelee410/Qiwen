#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=../phase6:../phase7:../phase8:../phase9
py=../../../work/follow/.venv/bin/python
if [[ ${1:-} != --reuse ]]; then
  "$py" -Bu collect19.py
  "$py" -Bu roles19.py
fi
for job in study19 confound19 fresh19; do
  "$py" -Bu "$job.py"
done
"$py" -B -m unittest -v test_phase10
