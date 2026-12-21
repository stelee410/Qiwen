"""Compare retained prompt states for one active inference and sequential independent tasks."""

import json
import re
import subprocess as sp
from pathlib import Path

from slots import api, footprint, server


def measure(cold, cap=8192, checkpoints=32):
    env = {
        "OLLAMA_HOST": "127.0.0.1:{port}",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NOPRUNE": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "LLAMA_ARG_CACHE_RAM": str(0 if cold else cap),
        "LLAMA_ARG_CTX_CHECKPOINTS": str(0 if cold else checkpoints),
    }
    with server(["ollama", "serve"], env, "/api/version") as (port, log, parent):

        def ask(i):
            s = (
                "预热"
                if i < 0
                else f"第{i}项。"
                + ("春夏秋冬朝露山水天地星辰江河湖海日月风雪"[i] * 640)
                + "。只回答是。"
            )
            p = {
                "model": "qwen3.5:4b",
                "stream": False,
                "think": False,
                "messages": [{"role": "user", "content": s}],
                "options": {"num_ctx": 8192, "temperature": 0, "num_predict": 4},
            }
            d = api(port, "/api/chat", p)
            return [
                d["prompt_eval_count"],
                d["eval_count"],
                d["prompt_eval_duration"] / 1e6,
                d.get("prompt_eval_cached_count"),
            ]

        ask(-1)
        pid = int(
            sp.check_output(
                ["pgrep", "-P", str(parent), "-x", "llama-server"], text=True
            ).strip()
        )
        txt = log.read_text()
        assert "n_slots = 1, n_ctx_slot = 8192" in txt
        print([s for s in txt.splitlines() if "prompt cache is" in s])
        warm = footprint(pid)
        rows = []
        for i in [*range(20), 19, 18, 17, 16, 15]:
            data = ask(i)
            rows.append({"i": i, "end": footprint(pid), "tokens_ms": data})
        txt = log.read_text()
        cache = re.findall("cache state: (.*)", txt)
        return {
            "off": cold,
            "cap": 0 if cold else cap,
            "limit": 0 if cold else checkpoints,
            "warm": warm,
            "rows": rows,
            "checkpoints": txt.count("created context checkpoint"),
            "last": cache[-1] if cache else None,
        }


if __name__ == "__main__":
    out = []
    for off in (False, True, True, False, False, True):
        r = measure(off)
        out.append(r)
        print(
            off,
            r["warm"],
            r["rows"][19],
            r["rows"][-1],
            r["checkpoints"],
            r["last"],
            flush=True,
        )
        Path("idle.json").write_text(json.dumps(out, indent=2))
