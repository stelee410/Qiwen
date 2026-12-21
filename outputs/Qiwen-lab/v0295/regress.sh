#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../v0294"
bash regress.sh
source env.sh
"$py" -m unittest -v test_294
node check_view.cjs
