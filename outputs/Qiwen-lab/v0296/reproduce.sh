#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0296-replica.XXXXXXXX)
echo "Replica $dest"
cp *.sh *.py *.md fresh.json "$dest/"
if [ -f lab.html ]; then cp lab.html check_view.cjs "$dest/"; fi
cd "$dest"
source env.sh
bash encode.sh
"$py" study296.py |tee results.log
"$py" follow296.py |tee follow.log
"$py" active296.py |tee active.log
"$py" export296.py
"$py" ../v0295/restart.py
bash regress.sh >regression.log 2>&1
"$py" -m unittest -v test_296 2>&1 |tee tests.log
if [ -f lab.html ]; then
  "$py" view296.py
  node check_view.cjs |tee view.log
fi
