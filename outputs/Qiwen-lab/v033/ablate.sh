#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
for mode in locked fixed reward; do
    "$py" -u bench33.py "$out/$mode.json" "$mode" trial | tee "$out/$mode.log"
done
