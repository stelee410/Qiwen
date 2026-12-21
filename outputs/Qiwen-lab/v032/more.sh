#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
one(){
 "$py" -u overlap.py "$out/$1.json" "$2" "$3" | tee "$out/$1.log"
}
one pipefixed1 frozen trial
one pipefixed2 frozen trial
one overlap2 online trial
one pipereg online regress
