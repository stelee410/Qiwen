#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
for name in freshref fresh1 fresh2; do
 "$py" -u transfer32.py "$out" "$name" | tee "$out/$name.log"
done
