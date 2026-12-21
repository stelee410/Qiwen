#!/bin/zsh
cd "${0:A:h}/../Qiwen-lab/phase13" || exit 1
url=http://127.0.0.1:18770
if curl --max-time 3 -fsS --noproxy '*' "$url/health" 2>/dev/null | grep -q qiwen22; then
  pid=$(lsof -nP -t -iTCP@127.0.0.1:18770 -sTCP:LISTEN)
  if [[ $pid == <-> ]] && ps -p "$pid" -o command= | grep -q 'server22.py$' && lsof -a -p "$pid" -d cwd -Fn | grep -Fxq "n$PWD"; then
    kill -INT "$pid"
    echo '已请求停止栖问课堂，正在进行的推理完成后退出。'
    exit 0
  fi
  echo '无法确认进程，未执行停止。'
  exit 1
fi
echo '栖问课堂当前未运行。'
