#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
for job in discover engine20 native20 verify20 blind20; do
  "$py" -Bu "$job.py"
done
"$py" -B -m unittest -v test_phase11
