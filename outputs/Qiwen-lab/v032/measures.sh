#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
cp adaptive.dylib "$out/"
cp ../v031/ahead.dylib "$out/"
bash launch.sh "$out" fixed1 frozen trial
bash launch.sh "$out" live1 online trial
bash launch.sh "$out" live2 online trial
bash launch.sh "$out" fixed2 frozen trial
bash launch.sh "$out" old2 old trial
bash launch.sh "$out" regression online regress
