#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
bash dependencies.sh
case "${1:-report}" in
 test) bash test.sh;exit;;
 full)
    out=$(mktemp -d ./run.XXXXXXXX)
    echo "$out"
    bash test.sh >"$out/tests.log" 2>&1
    shasum -a 256 ../v032/adaptive.dylib | cut -d ' ' -f1 > "$out/old.sha256"
    shasum -a 256 reward.dylib | cut -d ' ' -f1 > "$out/reward.sha256"
    export V33_PACK="$PWD/$out/weights.tmp.bin"
    trap 'rm -f "$V33_PACK"' EXIT
    bash start.sh "$out"
    bash measure.sh "$out"
    bash ablate.sh "$out"
    ;;
 report) out=${2:-run01};;
 *) echo 'bash run.sh test | full | report [run01]' >&2;exit 2;;
esac
"$py" audit33.py "$out"
"$py" controls.py "$out"
"$py" page.py "$out"
echo "$PWD/$out/index.html"
