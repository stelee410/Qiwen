#!/bin/zsh
cd "${0:A:h}/../Qiwen-lab/phase13" || exit 1
source ./env.sh
url=http://127.0.0.1:18770
class_ready() {
  curl --max-time 2 -fsS --noproxy '*' "$url/health" 2>/dev/null | grep -q qiwen22
}
if class_ready; then
  open -a "Google Chrome" "$url/growth"
  exit 0
fi
( for n in {1..60}; do
    if class_ready; then
      open -a "Google Chrome" "$url/growth"
      break
    fi
    sleep 0.5
  done ) &
exec "$py" -Bu server22.py
