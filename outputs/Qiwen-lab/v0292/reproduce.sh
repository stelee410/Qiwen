#!/bin/bash
# Full inference in a sibling folder. Existing archives remain unchanged.
set -eo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0292-replica.XXXXXXXX)
echo "Replica $dest"
cp *.py *.md *.sh *.cjs language.json unseen.json lab.html "$dest/"
cd "$dest"
source env.sh
mkdir archive
"$py" -c 'from worlds import VOC;import json;print(json.dumps(sorted(t.replace("{人}", "小林") for v in VOC.values() for t in v)))' | "$py" embed.py archive/input.npz
"$py" baseline.py archive/direct
"$py" study.py formal archive | tee formal.log
"$py" active.py additional formal archive | tee additional.log
"$py" controls.py
"$py" sweep.py
"$py" diagnostic.py
"$py" view.py
bash regress.sh >regression.log 2>&1
"$py" -m unittest -v test_292 2>&1 | tee tests.log
node check_view.cjs
