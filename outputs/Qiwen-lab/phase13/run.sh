#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p ../../../work/phase13
"$py" -Bu capture22.py
"$py" -Bu study22.py
bash resume.sh
"$py" -Bu controls22.py
"$py" -Bu sensitivity22.py
"$py" -B display22.py
"$py" -B -m unittest test_phase13
