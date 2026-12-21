#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0294-replica.XXXXXXXX)
echo "Replica $dest"
cp *.py *.sh *.md new.json requirements-sag.txt "$dest/"
if [ -f lab.html ]; then cp lab.html check_view.cjs "$dest/"; fi
cd "$dest"
source env.sh
if [ ! -x "$sagpy" ]; then
  uv venv --python "$py" ../../../work/sag294
  uv pip install --python "$sagpy" -r requirements-sag.txt
fi
bash encode.sh
"$py" experiment.py formal | tee results.log
"$py" gradient.py neural | tee gradient.log
"$py" provenance.py
"$sagpy" -B receipts.py retrieval 2>receipt.err | tee receipt.log
"$py" join.py
bash regress.sh > regression.log 2>&1
"$py" -m unittest -v test_294 2>&1 | tee tests.log
if [ -f lab.html ]; then
  "$py" view294.py
  node check_view.cjs | tee view.log
fi
