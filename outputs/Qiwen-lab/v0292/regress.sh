#!/bin/bash
set -eu
cd "$(dirname "$0")/../v0291"
bash regress.sh
source env.sh
"$py" -B -m unittest -v test_v0291
node check_view.cjs
"$py" - <<'PY'
from pathlib import Path
from final_run import evaluate
from measure import read
import json
report,rows=evaluate(Path("last"))
assert all(a["combined"]["passed"] for a in report.values())
assert json.loads(json.dumps(rows))==read("last/decisions.json")
print("v0291: 3552 archived decisions matched, 8/8 groups passed")
PY
