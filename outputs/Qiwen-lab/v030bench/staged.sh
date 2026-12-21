#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
root="$PWD"
out="$root/$1"
tmp=$(mktemp -d "$out/staging.XXXXXX")
cp engine.py native.py pager.c stage.h test_native.py allocate.py arc100.json "$tmp/"
cd "$tmp"
xcrun clang -std=c11 -D_DARWIN_C_SOURCE -O3 -Wall -Wextra -Werror -include stage.h -dynamiclib pager.c -o pager.dylib
"$py" -m unittest -v test_native >"$out/staged-test.log" 2>&1
"$py" -u engine.py "$out/staged.json" native 8 >"$out/staged.log" 2>&1
"$py" -u engine.py "$out/staged2.json" native 8 --perf >"$out/staged2.log" 2>&1
