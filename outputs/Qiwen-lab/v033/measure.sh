#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$1
bash launch.sh "$out" live1 reward long
bash launch.sh "$out" live2 reward long
bash launch.sh "$out" old2 old long
bash launch.sh "$out" regression reward regress
