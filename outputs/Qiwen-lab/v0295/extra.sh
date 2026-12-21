#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
"$py" -c 'import json; print(json.dumps(sorted(t.replace("{人}","小林") for group in json.load(open("validation.json")).values() for t in group)))' | "$py" ../v0293/extractor.py extra
