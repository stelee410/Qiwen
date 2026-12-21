#!/bin/bash
# Rebuild in a sibling directory so all archived scores and relative model paths survive.
set -euo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0291-replica.XXXXXXXX)
echo "Replica $dest"
cp *.py *.txt *.md *.sh *.cjs lab.html pilot.json "$dest/"
cd "$dest"
source env.sh
mkdir history
"$py" - <<'PY'
from datasets import historical
from measure import write
write('history/inputs.json', sorted({s for d in historical() for s in d.bank+d.queries}))
PY
"$py" encode_rel.py <history/inputs.json >history/raw.jsonl
"$py" historical.py | tee history/run.log
"$py" run.py fresh | tee fresh.log
"$py" counter.py
"$py" education.py transfer | tee transfer.log
"$py" final_run.py last | tee last.log
"$py" omit_lesson.py
"$py" replay.py
"$py" -m unittest -v test_v0291 2>&1 | tee tests.log
node check_view.cjs
bash regress.sh > full_regression.log 2>&1
