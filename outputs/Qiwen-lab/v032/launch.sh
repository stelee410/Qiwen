#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1; name=$2; arm=$3; suite=$4
test ! -e "$out/$name.json"
echo "$name $arm $suite" >>"$out/order.txt"
"$py" -u bench32.py "$out/$name.json" "$arm" "$suite" | tee "$out/$name.log"
