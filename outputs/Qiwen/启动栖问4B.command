#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
url=http://127.0.0.1:18765
is4b() {
  curl -fsS --noproxy '*' "$url/state" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin);sys.exit((d.get("runtime") or {}).get("backend")!="local" or d.get("model")!="qwen3.5:4b")' 2>/dev/null
}
if curl -fsS --noproxy '*' "$url/state" >/dev/null 2>&1; then
  if is4b; then
    open -a "Google Chrome" "$url/"
    exit 0
  fi
  echo '已有其他实例运行。请先用「停止栖问」关闭原工作台再切换。'
  exit 1
fi
( for n in {1..100}; do
    if is4b; then
      open -a "Google Chrome" "$url/"
      break
    fi
    sleep 0.4
  done ) &
exec python3 -B server.py --backend local4
