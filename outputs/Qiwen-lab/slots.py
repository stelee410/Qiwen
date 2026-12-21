"""macOS. Local qwen3.5:4b only. Never calls or reconfigures the user's running Ollama."""

import ctypes
import http.client
import json
import os
import re
import signal
import socket
import subprocess as sp
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


def api(port, path, data=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        c.request(
            "GET" if data is None else "POST",
            path,
            None if data is None else json.dumps(data),
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(r.status, r.read()[:300])
        return json.load(r)
    finally:
        c.close()


@contextmanager
def server(cmd, env, health):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "server.log"
        with log.open("wb") as f:
            proc = sp.Popen(
                [i.replace("{port}", str(port)) for i in cmd],
                env={
                    **os.environ,
                    **{k: v.replace("{port}", str(port)) for k, v in env.items()},
                },
                start_new_session=True,
                stdout=f,
                stderr=sp.STDOUT,
            )
            try:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError(log.read_text()[-1500:])
                    try:
                        api(port, health)
                        break
                    except (OSError, RuntimeError):
                        time.sleep(0.1)
                else:
                    raise TimeoutError("server")
                yield port, log, proc.pid
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(5)
                    except sp.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


usage = ctypes.CDLL(None).proc_pid_rusage


def footprint(pid):
    # Darwin rusage_info_v2. 16-byte UUID, 7 uint64_t fields, then ri_phys_footprint.
    buf = (ctypes.c_uint64 * 20)()
    if usage(pid, 2, ctypes.byref(buf)) != 0:
        raise OSError(pid)
    return round(buf[9] / 2**20, 2)


def trial(ctx, n):
    env = {
        "OLLAMA_HOST": "127.0.0.1:{port}",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NOPRUNE": "1",
        "OLLAMA_NUM_PARALLEL": str(n),
    }
    with server(["ollama", "serve"], env, "/api/version") as (port, log, parent):

        def ask(i):
            text = (
                "预热"
                if i < 0
                else "编号"
                + str(i)
                + "。"
                + ("云山海风林松石泉"[i] * 640)
                + "。请从一开始依次列出一千个正整数。"
            )
            p = {
                "model": "qwen3.5:4b",
                "stream": False,
                "think": False,
                "messages": [{"role": "user", "content": text}],
                "options": {
                    "num_ctx": ctx,
                    "temperature": 0,
                    "num_predict": 2 if i < 0 else 80,
                },
            }
            d = api(port, "/api/chat", p)
            return [d["prompt_eval_count"], d["eval_count"]]

        ask(-1)
        info = api(port, "/api/ps")["models"][0]
        pid = int(
            sp.check_output(
                ["pgrep", "-P", str(parent), "-x", "llama-server"], text=True
            ).strip()
        )
        txt = log.read_text()
        slots, actual = map(
            int, re.search(r"n_slots = (\d+), n_ctx_slot = (\d+)", txt).groups()
        )
        assert actual == ctx and (not n or slots == n)

        def size(k):
            return round(
                sum(
                    map(
                        float,
                        re.findall(r" " + k + r" buffer size =\s*([.\d]+) MiB", txt),
                    )
                ),
                2,
            )

        warm = footprint(pid)
        samples = [warm]
        with ThreadPoolExecutor(5) as pool:
            futures = [pool.submit(ask, i) for i in range(5)]
            while not all(f.done() for f in futures):
                samples.append(footprint(pid))
                time.sleep(0.02)
            tokens = [f.result() for f in futures]
        return {
            "ctx": ctx,
            "requested": n,
            "slots": slots,
            "model": info["digest"][:12],
            "runner": info["runner"],
            "weights": size("model"),
            "kv": size("KV"),
            "recurrent": size("RS"),
            "ollama": round(info["size"] / 2**20, 2),
            "warm": warm,
            "peak": max(samples),
            "end": footprint(pid),
            "tokens": tokens,
        }


if __name__ == "__main__":
    rows = []
    for ctx in (8192, 32768):
        for n in [0, 1, 5, 5, 1, 1, 5] if ctx == 8192 else [1, 5, 5, 1, 1, 5]:
            r = trial(ctx, n)
            rows.append(r)
            print(r, flush=True)
            Path("slots.json").write_text(json.dumps(rows, indent=2))
