#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d ../v0293-replica.XXXXXXXX)
echo "Replica: $dest"
cp *.py *.sh *.md *.cjs lab.html tutorial.json holdout.json final_material.json example.json "$dest/"
cd "$dest"
source env.sh
"$py" inventory.py | "$py" extractor.py cache | tee extract.log
"$py" run293.py formal cache | tee formal.log
"$py" -c 'from inventory import *;print(json.dumps(sorted(k for v in read("final_material.json").values() for k in listed(v))))' | "$py" extractor.py final_cache | tee final_extract.log
"$py" follow.py followup formal cache final_cache | tee followup.log
"$py" audit293.py
"$py" counter.py
"$py" bundle.py
"$py" use.py example.json >example_result.json
bash regress.sh >regression.log 2>&1
"$py" -m unittest -v test_v0293 2>&1 | tee tests.log
"$py" view293.py
node check_view.cjs
