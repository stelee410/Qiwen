#!/bin/bash
set -eu
cd "$(dirname "$0")"
xcrun clang -std=c11 -D_DARWIN_C_SOURCE -O3 -Wall -Wextra -Werror -dynamiclib reward.c -o "reward.$$.dylib"
mv "reward.$$.dylib" reward.dylib
