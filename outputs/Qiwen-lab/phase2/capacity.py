"""Replay identical interruptions on isolated text-only single-slot llama-server processes."""

import http.client
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import (
    chat,
    cmd,
    digest,
    digest9,
    footprint,
    model,
    q9,
    save,
    server,
    verify,
)

budget = 8192
configs = {
    "default": (8192, 32),
    "cp1": (8192, 1),
    "mid": (1024, 1),
    "small": (512, 1),
    "cold": (0, 0),
}


def swap():
    return float(
        re.search(
            r"used = ([.0-9]+)M",
            subprocess.check_output(["sysctl", "vm.swapusage"], text=True),
        ).group(1)
    )


def load_mode(m):
    # Page-aligned GGUF mappings can evade Darwin physical footprint accounting.
    return os.environ.get("QIWEN_LOAD_MODE", "none" if m == q9 else "auto")


def launch(m, label):
    cap, cp = configs[label]
    return server(
        [
            cmd[0],
            "--model",
            str(m),
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
            "--no-webui",
            "--offline",
            "--no-mmproj",
            "--load-mode",
            load_mode(m),
            "-np",
            "1",
            "-c",
            "8192",
            "-b",
            "512",
            "-ub",
            "512",
            "--cache-ram",
            str(cap),
            "--ctx-checkpoints",
            str(cp),
            "--no-kv-unified",
            "--log-verbosity",
            "4",
        ],
        {},
        "/health",
    )


def run_stream(port, text, interrupt=False):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = time.perf_counter()
        con.request(
            "POST",
            "/completion",
            json.dumps(
                {
                    "prompt": chat(text),
                    "temperature": 0,
                    "seed": 37,
                    "n_predict": 36,
                    "stream": True,
                    "cache_prompt": True,
                }
            ),
            {"Content-Type": "application/json"},
        )
        res = con.getresponse()
        if res.status != 200:
            raise RuntimeError(res.read()[:300])
        first = None
        tokens = 0
        output = ""
        for line in res:
            if not line.startswith(b"data:"):
                continue
            d = json.loads(line[5:])
            if d.get("error"):
                raise ValueError(d)
            output += d.get("content", "")
            if output.strip() and first is None:
                first = time.perf_counter()
            if not d["stop"]:
                tokens += 1
                if interrupt and tokens == 4:
                    break
            else:
                break
        end = time.perf_counter()
        assert first and (d.get("stop") or interrupt)
        t = d.get("timings", {})
        return {
            "answer": output.strip(),
            "tokens": t.get("predicted_n", tokens),
            "first_ms": round((first - start) * 1000, 2),
            "total_ms": round((end - start) * 1000, 2),
            "cache": d.get("tokens_cached"),
            "prompt_n": t.get("prompt_n"),
            "decode_ms": t.get("predicted_ms"),
            "interrupted": not d.get("stop"),
        }
    finally:
        con.close()


def bg(j, k, prev, cycle):
    data = [(cycle * 71 + j * 113 + i * 67 + 317) % 9000 + 1000 for i in range(8)]
    text = f"记录{cycle}，项目{j}。请从下面的交接记录中提取指定批次的四个编号。\n"
    text += "".join(
        f"验收项{i:02d}：材料已入库，待确认包装与数量。\n"
        for i in range([5, 14, 28, 38, 52][j])
    )
    text += (
        "甲批编号："
        + ",".join(map(str, data[:4]))
        + "。乙批编号："
        + ",".join(map(str, data[4:]))
        + "。\n"
    )
    if prev:
        text += "已结束的阶段结果：" + "；".join(prev) + "。\n"
    ix = [0, 4, 0][k]
    text += ["提取甲批", "提取乙批", "复核并再写一次甲批"][
        k
    ] + "。严格按原顺序，仅输出四个编号，以英文逗号分隔。"
    return text, data[ix : ix + 4]


def fg(i, cycle):
    x = 23 + (cycle * 7 + i * 11) % 65
    y = 13 + (i * 5 + cycle) % 29
    if i % 3 == 0:
        return f"快速回答，仅写数字。{x} 加 {y} 等于多少？", [x + y]
    if i % 3 == 1:
        return f"速记单{cycle}，甲站有{x}人，乙站有{y}人。乙站有几人？仅输出数字。", [y]
    return f"工单{cycle}的编号是{x}{y}。请直接重复编号，仅输出数字。", [100 * x + y]


def replay(port, pid, cycle):
    history = [[] for _ in range(5)]
    events = []

    def call(role, i, pair, cut=False):
        text, gold = pair
        r = run_stream(port, text, cut)
        if cut and not r["interrupted"]:
            raise RuntimeError("missed interruption")
        nums = list(map(int, re.findall(r"\d+", r["answer"])))
        r.update(
            role=role,
            index=i,
            gold=gold,
            ok=None if cut else nums == gold,
            mib=footprint(pid),
        )
        events.append(r)
        return r["answer"]

    for k in range(3):
        for j in range(5):
            i = k * 5 + j
            task = bg(j, k, history[j], cycle)
            if k != 1:
                call("cut", i, task, True)
            call("fg", i, fg(i, cycle))
            history[j].append(call("bg", i, task))
    return events


def summarize(e):
    def subset(role):
        return [r for r in e if r["role"] == role]

    def p95(a):
        return sorted(a)[math.ceil(0.95 * len(a)) - 1]

    bgrows = subset("bg")
    return {
        "fg_p95": p95([r["first_ms"] for r in subset("fg")]),
        "fg_median": statistics.median([r["first_ms"] for r in subset("fg")]),
        "bg_tps": round(
            sum(r["tokens"] for r in bgrows)
            * 1000
            / sum(r["decode_ms"] for r in bgrows),
            2,
        ),
        "fg_hit": sum(r["ok"] for r in subset("fg")),
        "bg_hit": sum(r["ok"] for r in bgrows),
        "wasted": sum(r["tokens"] for r in subset("cut")),
        "bg_first": statistics.median(r["first_ms"] for r in bgrows),
    }


def measure(m, label, rep, smoke=False):
    before = swap()
    with launch(m, label) as (port, log, pid):
        init = footprint(pid)
        txt = log.read_text()
        if "n_slots = 1, n_ctx_slot = 8192" not in txt:
            raise RuntimeError(txt[-1800:])
        cache = re.search("prompt cache is (.*)", txt).group(1)
        cap, cp = configs[label]
        assert str(cap) + " MiB" in cache if cap else "disabled" in cache
        params = [
            s.split("print_info: ")[-1]
            for s in txt.splitlines()
            if any(
                k in s
                for k in [
                    "model params",
                    "model ftype",
                    "model size",
                    "model buffer size",
                    "KV buffer size",
                    "RS buffer size",
                ]
            )
        ]
        peak = [init]
        stop = threading.Event()

        def sample():
            while not stop.wait(0.01):
                peak[0] = max(peak[0], footprint(pid))

        mon = threading.Thread(target=sample, daemon=True)
        mon.start()
        try:
            run_stream(port, "直接写出数字 3。")
            warm = footprint(pid)
            start = time.perf_counter()
            e = replay(port, pid, rep)
            elapsed = time.perf_counter() - start
        finally:
            stop.set()
            mon.join()
        if (
            subprocess.run(
                ["pgrep", "-P", str(pid)], capture_output=True, check=False
            ).returncode
            != 1
        ):
            raise RuntimeError("Unexpected child process")
        end = footprint(pid)
        record = {
            "label": label,
            "rep": rep,
            "digest": digest if m == model else digest9,
            "cap": cap,
            "cp": cp,
            "cache": cache,
            "load_mode": load_mode(m),
            "params": params,
            "init": init,
            "warm": warm,
            "end": end,
            "peak": max(peak[0], end),
            "seconds": elapsed,
            "swap_before": before,
            "swap_end": swap(),
            "summary": summarize(e),
            "events": e,
        }
        print(
            label, rep, record["peak"], round(elapsed, 2), record["summary"], flush=True
        )
        return record


if __name__ == "__main__":
    size = sys.argv[1]
    m = {"4": model, "9": q9}[size]
    verify(m)
    if len(sys.argv) > 2:
        r = measure(m, sys.argv[2], 0)
        save("pilot/smoke" + size + ".json", r)
    else:
        Path("runs").mkdir(exist_ok=True)
        for rep, order in enumerate(
            [
                ["default", "mid", "cold", "cp1", "small"],
                ["small", "cp1", "cold", "mid", "default"],
                ["mid", "small", "default", "cold", "cp1"],
            ]
        ):
            for label in order:
                p = Path("runs") / f"{size}-{label}-{rep}.json"
                if not p.exists():
                    save(p, measure(m, label, rep))
