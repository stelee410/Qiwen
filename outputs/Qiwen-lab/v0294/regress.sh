#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../v0293"
bash regress.sh
source env.sh
"$py" -m unittest -v test_v0293
node check_view.cjs
