#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xcrun clang -std=c11 -D_DARWIN_C_SOURCE -O3 -Wall -Wextra -Werror -dynamiclib pager.c -o "pager.$$.dylib"
mv "pager.$$.dylib" pager.dylib
