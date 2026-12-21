#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=../phase6
export PYTHONDONTWRITEBYTECODE=1
py=../../../work/follow/.venv/bin/python
"$py" native7.py
"$py" learn7.py
for mode in resident matched paged; do
    "$py" validate7.py "$mode"
done
"$py" school.py
"$py" report7.py
"$py" resume7.py
"$py" -m unittest -v test_phase7
