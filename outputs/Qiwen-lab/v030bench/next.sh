#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
out=$1
run_case(){
  label=$1
  shift
  "$py" -u engine.py "$out/$label.json" "$@" >"$out/$label.log" 2>&1 || { tail -18 "$out/$label.log"; exit 1; }
  tail -2 "$out/$label.log"
}
run_case native native 8
run_case native12 native 12
run_case native2 native 8 --perf
run_case layer2 layer 8 --perf
run_case uniform2 uniform 8 --perf
