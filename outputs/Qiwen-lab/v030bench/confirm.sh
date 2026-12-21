#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
dir="$1/clean"
mkdir "$dir"
cp "$1/allocation.json" "$dir/"
for arm in resident wired uniform; do
  "$py" -u confirm.py "$dir" "$arm" | tee "$dir/$arm.log"
done
