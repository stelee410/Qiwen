#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
"$py" -c 'import json; d=json.load(open("new.json")); print(json.dumps(sorted(t.replace("{人}","小林") for group in d.values() for t in group)))' | "$py" ../v0293/extractor.py cache
