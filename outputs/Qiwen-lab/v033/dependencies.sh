#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f ../v030bench/pager.dylib ]]; then bash ../v030bench/build.sh; fi
if [[ ! -f ../v031/pager.dylib ]]; then
  cmp ../v030bench/pager.c ../v031/pager.c
  cp ../v030bench/pager.dylib ../v031/pager.dylib
fi
if [[ ! -f ../v031/ahead.dylib ]]; then bash ../v031/build.sh; fi
if [[ ! -f ../v032/adaptive.dylib ]]; then bash ../v032/build.sh; fi
