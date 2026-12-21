#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
if [[ ! -f adaptive.dylib ]]; then bash build.sh; fi
exec "$py" try32.py "$@"
