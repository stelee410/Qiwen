#!/bin/zsh
cd "${0:A:h}/../Qiwen-lab/phase4" || exit 1
python_bin="$PWD/../../../work/follow/.venv/bin/python"
url=http://127.0.0.1:18766
is_studio() {
  curl -fsS --noproxy '*' "$url/examples" 2>/dev/null | grep -q '整理资料'
}
if is_studio; then
  open -a "Google Chrome" "$url/"
  exit 0
fi
( for n in {1..40}; do
    if is_studio; then
      open -a "Google Chrome" "$url/"
      break
    fi
    sleep 0.4
  done ) &
exec "$python_bin" -B studio.py
