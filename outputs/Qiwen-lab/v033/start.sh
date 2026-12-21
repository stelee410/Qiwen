#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
mkdir -p "$out"
cp ../v032/run01/{allocation,calibration}.json "$out/"
cmp arc100.json ../v030bench/arc100.json
"$py" ../v030bench/verify_weights.py >"$out/weights.log"
"$py" ../v031/clone.py "$V33_PACK"
bash launch.sh "$out" ref resident long
bash launch.sh "$out" old1 old long
