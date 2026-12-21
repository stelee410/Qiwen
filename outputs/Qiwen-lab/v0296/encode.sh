#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
"$py" - <<'PY' | "$py" ../v0293/extractor.py cache
import json
s=sorted(t.replace("{人}","小林") for lex in json.load(open("fresh.json")).values() for group in lex.values() for t in group)
assert len(set(s))==len(s)==40
print(json.dumps(s))
PY
