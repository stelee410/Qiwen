#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
bash dependencies.sh
bash build.sh
t=$(mktemp -d)
trap 'rm -f "$t/test"; rmdir "$t"' EXIT
xcrun clang -std=c11 -D_DARWIN_C_SOURCE -O1 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all test_policy.c -o "$t/test"
"$t/test"
"$py" -m unittest -v test_policy test_route test_audit
(cd ../v032; bash run.sh test)
