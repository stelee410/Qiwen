#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0295-replica.XXXXXXXX)
echo "Replica $dest"
cp *.sh *.py *.md material.json validation.json "$dest/"
if [ -f lab.html ]; then cp lab.html check_view.cjs "$dest/"; fi
cd "$dest"
source env.sh
if [ ! -x "$sagpy" ]; then
  uv venv --python "$py" ../../../work/sag294
  uv pip install --python "$sagpy" -r ../v0294/requirements-sag.txt
fi
bash encode.sh
"$py" run.py formal | tee results.log
"$py" export.py
"$py" restart.py
bash extra.sh
"$py" protection.py diagnostic >diagnostic.log
"$sagpy" -B fetch.py ledger 2>fetch.err | tee fetch.log
"$py" revise.py
"$sagpy" -B check_ledger.py >ledger_check.log 2>&1
bash regress.sh >regression.log 2>&1
"$py" -m unittest -v test_295 2>&1 | tee tests.log
if [ -f lab.html ]; then
  "$py" view295.py
  node check_view.cjs | tee view.log
fi
