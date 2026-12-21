#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if curl -fsS --noproxy '*' http://127.0.0.1:18765/state >/dev/null 2>&1; then
  open -a "Google Chrome" http://127.0.0.1:18765/
  exit 0
fi
if ! curl -fsS --noproxy '*' http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  open -a Ollama
  for n in {1..25}; do
    curl -fsS --noproxy '*' http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
fi
( for n in {1..25}; do
    if curl -fsS --noproxy '*' http://127.0.0.1:18765/state >/dev/null 2>&1; then
      open -a "Google Chrome" http://127.0.0.1:18765/
      break
    fi
    sleep 0.3
  done ) &
exec python3 -B server.py
