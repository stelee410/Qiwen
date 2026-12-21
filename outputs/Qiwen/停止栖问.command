#!/bin/zsh
cd "${0:A:h}" || exit 1
lock="$PWD/data/personal.sqlite.lock"
if [[ -f "$lock" ]]; then
  for pid in $(/usr/sbin/lsof -t "$lock" 2>/dev/null); do
    if /bin/ps -p "$pid" -o command= | /usr/bin/grep -q 'server\.py' && /usr/sbin/lsof -nP -a -p "$pid" -iTCP:18765 -sTCP:LISTEN -t >/dev/null; then
      kill -INT "$pid"
      echo '已请求停止栖问。Ollama 保持原状。'
      exit 0
    fi
  done
fi
echo '默认端口上没有正在运行的栖问服务。'
