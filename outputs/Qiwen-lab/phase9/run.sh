#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=../phase6:../phase7:../phase8
py=../../../work/follow/.venv/bin/python
if [[ ${1:-} != --reuse ]]; then "$py" -Bu semantic.py; fi
for job in benchmark audit restart consolidate challenge curriculum clock_lesson; do
  "$py" -Bu "$job.py"
done
"$py" -B -m unittest -v test_phase9
