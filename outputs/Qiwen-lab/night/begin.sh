#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
for i in {1..75}; do
    if [[ -s signals.json ]]; then break; fi
    sleep 1
done
[[ -s signals.json ]]
for step in {0..10}; do
    [[ -f "main-31-$(printf '%02d' "$step").json" ]] || "$py" -Bu learn.py main 31 "$step"
done
