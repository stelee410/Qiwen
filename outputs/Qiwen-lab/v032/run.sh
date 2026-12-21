#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
tests(){
 "$py" -m unittest -v test_adaptive test_audit32 test_overlap test_ahead test_score test_native test_phase6
 (cd ../v030bench; "$py" -m unittest -v test_report)
}
case "${1:-report}" in
 test) bash build.sh; tests; exit ;;
 full)
   out=$(mktemp -d ./run.XXXXXXXX)
   echo "$out"
   bash build.sh
   tests >"$out/tests.log" 2>&1
   bash prepare.sh "$out"
   trap 'rm -f "$V32_PACK"' EXIT
   bash launch.sh "$out" ref resident trial
   bash launch.sh "$out" old1 old trial
   bash measures.sh "$out"
   "$py" -u overlap.py "$out/overlap.json" online trial | tee "$out/overlap.log"
   "$py" check_overlap.py "$out"
   bash more.sh "$out"
   bash holdout.sh "$out"
   bash revisit.sh "$out"
   ;;
 report) out=${2:-run01} ;;
 *) echo 'bash run.sh [test|report [run01]|full]' >&2; exit 2;;
esac
"$py" audit32.py "$out"
if [[ -e "$out/overlap.json" ]]; then
  "$py" audit_extra.py "$out"
  "$py" check_overlap.py "$out" revisit
fi
"$py" page32.py "$out"
echo "$PWD/$out/index.html"
"$py" check_page32.py "$out"
