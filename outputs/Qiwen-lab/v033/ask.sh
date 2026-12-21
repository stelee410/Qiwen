#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
bash dependencies.sh
if [[ ! -e reward.dylib || reward.c -nt reward.dylib ]];then bash build.sh; fi
exec "$py" try33.py "$@"
