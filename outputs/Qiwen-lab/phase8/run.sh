#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=../phase6:../phase7
py=../../../work/follow/.venv/bin/python
if [[ ${1:-} != --reuse ]]; then "$py" -Bu collect.py; fi
"$py" -Bu trials.py
"$py" -Bu verify8.py
"$py" -B summary8.py
"$py" -B -m unittest -v test_phase8
