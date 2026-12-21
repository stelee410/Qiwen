#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
for mode in resident gpu sync; do
 "$py" -u sustained31.py "$1" "$mode" | tee "$1/long_$mode.log"
done
"$py" sustained31.py "$1" audit
