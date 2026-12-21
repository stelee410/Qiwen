#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
"$py" -c 'import json; d=json.load(open("material.json")); a=sorted(t.replace("{人}","小林") for lex in d.values() for group in lex.values() for t in group); assert len(set(a))==len(a)==60; print(json.dumps(a))' | "$py" ../v0293/extractor.py cache
