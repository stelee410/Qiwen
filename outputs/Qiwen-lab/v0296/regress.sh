#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../v0295"
bash regress.sh
source env.sh
"$py" -m unittest -v test_295
node check_view.cjs
"$sagpy" -B check_ledger.py
