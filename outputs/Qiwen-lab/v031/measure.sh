#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
cp ahead.dylib pager.dylib "$out/"
test ! -e "$out/order.txt"
measure(){
  echo "$@" | tee -a "$out/order.txt"
  "$py" -u driver.py "$out/$1.json" "$2" "$3" >"$out/$1.log" 2>&1 || { tail -25 "$out/$1.log"; exit 1; }
  head -3 "$out/$1.log"
  tail -1 "$out/$1.log"
}
measure resident resident full
measure extra_ref resident extra
measure old1 v030 perf
measure sync1 sync perf
measure gpu1 gpu full
measure gpu2 gpu perf
measure sync2 sync perf
measure old2 v030 perf
measure legacy gpu legacy
measure extra gpu extra
measure extra_sync sync extra
