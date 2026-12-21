#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
"$py" -u bench32.py "$1/revisit.json" online trial | tee "$1/revisit.log"
"$py" check_overlap.py "$1" revisit
