#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
exec /usr/bin/caffeinate -i "$py" -Bu stream.py
