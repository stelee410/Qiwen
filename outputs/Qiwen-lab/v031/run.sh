#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
test_suite(){
  "$py" -m unittest -v test_ahead test_score test_native test_phase6
  (cd ../v030bench; "$py" -m unittest -v test_report)
}
case "${1:-report}" in
  test) bash build.sh; test_suite; exit ;;
  report) out=${2:-run01} ;;
  full)
    out=$(mktemp -d ./run.XXXXXXXX)
    echo "$out"
    bash build.sh
    test_suite >"$out/tests.log" 2>&1
    cp ../v030bench/run01/allocation.json "$out/"
    (cd ../v030bench; uv run --offline --isolated --no-project --python "$py" --with duckdb==2.0.1 python dataset_check.py) >"$out/dataset.log"
    cmp arc100.json ../v030bench/arc100.json
    "$py" ../v030bench/verify_weights.py | tee "$out/weights.log"
    file=../../../work/phase6/v031-io.bin
    if [[ -e "$file" ]]; then echo "An existing experiment owns $file. Use report or wait for cleanup." >&2; exit 1; fi
    "$py" clone.py "$file"
    trap 'rm -f "$file" "$out/calibration.npz"' EXIT
    "$py" collect.py "$out/calibration.npz" >"$out/collect.log"
    "$core" -B calibrate31.py "$out/calibration.npz" "$out" >"$out/ane.log" 2>&1
    bash measure.sh "$out"
    bash sustained.sh "$out"
    ;;
  *) echo 'bash run.sh test | report [run01] | full' >&2; exit 2;;
esac
"$py" score.py "$out"
"$py" sustained31.py "$out" audit
"$py" dashboard31.py "$out"
"$py" check_page.py "$out"
echo "$PWD/$out/index.html"
