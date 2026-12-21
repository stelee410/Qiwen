#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
case "${1:-report}" in
 report) out="${2:-run01}" ;;
 full)
  out=$(mktemp -d ./run.XXXXXXXX)
  echo "$out"
  bash build.sh
  cp pager.dylib "$out/"
  "$py" -m unittest -v test_phase6 test_native test_report >"$out/tests.log" 2>&1
  uv run --offline --isolated --no-project --python "$py" --with duckdb==2.0.1 python dataset_check.py | tee "$out/dataset.log"
  "$py" verify_weights.py | tee "$out/weights.log"
  "$py" calibrate.py "$out/routes.json" >"$out/calibrate.log"
  "$py" allocate.py "$out" >"$out/allocate.log"
  echo 'resident uniform layer native native12 native2 layer2 uniform2 staged staged2 wired2 wired native12r' >"$out/order.txt"
  "$py" -u engine.py "$out/resident.json" resident 0 | tee "$out/resident.log"
  for mode in uniform layer; do
    "$py" -u engine.py "$out/$mode.json" "$mode" 8 | tee "$out/$mode.log"
  done
  bash next.sh "$out"
  bash staged.sh "$out"
  "$py" -u wired.py "$out/wired2.json" --perf | tee "$out/wired2.log"
  "$py" -u wired.py "$out/wired.json" | tee "$out/wired.log"
  "$py" -u engine.py "$out/native12r.json" native 12 --perf | tee "$out/native12r.log"
  bash confirm.sh "$out"
  "$py" audit.py "$out" | tee "$out/audit.log"
  core=../../../work/phase5/core/bin/python
  "$py" router_input.py "$out" >"$out/router.log"
  "$core" -B core_probe.py "$out" >"$out/core.log" 2>&1
  "$py" shared.py mlx "$out"
  "$core" -B shared.py core "$out" >"$out/shared.log" 2>&1
  ;;
 *) echo 'bash run.sh [report [run01] | full]' >&2; exit 2 ;;
esac
"$py" report.py "$out"
"$py" clean_report.py "$out"
"$py" dashboard.py "$out"
echo "$PWD/$out/index.html"
