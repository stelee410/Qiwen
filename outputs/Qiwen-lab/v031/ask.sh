#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
if [[ ! -e ahead.dylib ]]; then bash build.sh; fi
exec "$py" try31.py "$@"
