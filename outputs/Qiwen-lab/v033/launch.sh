#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
test ! -e "$1/$2.json"
echo "$2 $3 $4" >>"$1/order.txt"
"$py" -u bench33.py "$1/$2.json" "$3" "$4" | tee "$1/$2.log"
