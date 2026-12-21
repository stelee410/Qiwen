"""Exclusive 9B rehearsal: inference, unload, fit, reload, switch and roll back.
No personal DB or app service. All generated calls are inert.
"""

import ctypes
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from dataset import eligible
from live import APP, save

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(APP), str(HERE.parent / "phase2")]
from local_runtime import DIGEST, HOST, LocalRuntime, read_memory
from tooltest import tool


class Sampler:
    def __init__(self):
        self.phase = "start"
        self.peaks = {}
        self.end = threading.Event()
        self.error = None
        self.lib = ctypes.CDLL(None)
        self.worker = threading.Thread(target=self.watch, daemon=True)

    def collect(self, pid):
        pids = (ctypes.c_int * 32)()
        try:
            rss, phys, _ = read_memory(pid)
        except ProcessLookupError:
            return []
        n = self.lib.proc_listchildpids(pid, pids, ctypes.sizeof(pids))
        assert n < len(pids)
        rows = [dict(pid=pid, rss=rss, physical=phys)]
        for child in pids[: max(0, n)]:
            rows.extend(self.collect(child))
        return rows

    def watch(self):
        try:
            while not self.end.wait(0.04):
                phase = self.phase
                parts = self.collect(os.getpid())
                if phase != self.phase:
                    continue
                if phase == "fit" and len(parts) >= 3:
                    phase = "tokenize"
                v = self.peaks.setdefault(
                    phase, dict(samples=0, rss=0, physical=0, combined=0)
                )
                v["samples"] += 1
                for key in ("rss", "physical"):
                    v[key] = max(v[key], round(sum(p[key] for p in parts), 2))
                combined = round(sum(max(p["rss"], p["physical"]) for p in parts), 2)
                if combined > v["combined"]:
                    v.update(combined=combined, processes=parts)
        except BaseException as exc:
            self.error = exc


class LabRuntime(LocalRuntime):
    adapter = None
    temperature = 0

    def extra_flags(self):
        return (
            ["--lora", str(self.adapter), "--lora-init-without-apply"]
            if self.adapter
            else []
        )

    def switch(self, enable):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=10)
        try:
            conn.request(
                "POST",
                "/lora-adapters",
                json.dumps([dict(id=0, scale=int(enable))]),
                self.headers,
            )
            response = conn.getresponse()
            if response.status != 200 or not json.load(response)["success"]:
                raise RuntimeError("LoRA toggle failed")
        finally:
            conn.close()

    def post(self, path, payload):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=90)
        try:
            conn.request("POST", path, json.dumps(payload), self.headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(response.status, response.read()[:200])
            return json.load(response)
        finally:
            conn.close()

    def select(self, msgs, tools, enabled):
        # Only use this method for an already established reminder intent in the sandbox.
        prompt = self.post(
            "/apply-template",
            dict(
                messages=msgs,
                tools=tools,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )["prompt"]
        if self.adapter:
            self.switch(enabled)
        try:
            choice = self.post(
                "/completion",
                dict(
                    prompt=prompt + "<tool_call>\n<function=add",
                    n_predict=1,
                    cache_prompt=False,
                    temperature=0,
                    seed=73,
                ),
            )["content"]
        finally:
            if self.adapter:
                self.switch(False)
        return [t for t in tools if t["function"]["name"] == "add" + choice]


def messages(q):
    return [
        dict(
            role="system",
            content="需要记录时调用一个合适工具，严格照抄动作、日期和时刻，没有时刻时填空字符串。不要求记录就直接回答。",
        ),
        dict(role="user", content=q),
    ]


def noop(*args):
    pass


def probe(rt, mode):
    rows = [
        ("下周四请提醒我擦拭展柜。", "add_task"),
        ("下周四上午十点请提醒我擦拭展柜。", "add_event"),
        ("请把下周四擦拭展柜放进日历。", "add_event"),
        ("把下周四上午十点擦拭展柜加进待办清单。", "add_task"),
    ]
    results = []
    schema = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]
    for q, gold in rows:
        msgs = messages(q)
        active = mode == "adapt" and eligible(q)
        names = []
        arguments = []
        for tools in (schema, schema[::-1]):
            chosen = rt.select(msgs, tools, active) if eligible(q) else tools
            calls = []
            if chosen:
                _, calls, _ = rt.generate(msgs, 100, chosen, False, noop, noop)
            names.append(calls[0]["function"]["name"] if len(calls) == 1 else None)
            arguments.append(
                calls[0]["function"]["arguments"] if len(calls) == 1 else None
            )
        results.append(
            dict(
                text=q,
                enabled=active,
                expected=gold,
                names=names,
                arguments=arguments,
                correct=names == [gold, gold],
            )
        )
    return results


def run():
    rt = LabRuntime()
    meter = Sampler()
    meter.worker.start()
    data = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            meter.phase = "before"
            rt.boot(noop)
            data["before"] = probe(rt, "before")
            previous = rt.proc
            rt.release()
            assert previous.poll() is not None and rt.proc is None
            meter.phase = "fit"
            subprocess.run(
                [sys.executable, "-B", str(HERE / "stream_fit.py"), "--nine"],
                cwd=tmp,
                check=True,
            )
            meta = json.loads((Path(tmp) / "fit.json").read_text())
            adapter = Path(tmp) / "paired.gguf"
            assert (
                meta["base_sha"] == DIGEST
                and hashlib.sha256(adapter.read_bytes()).hexdigest() == meta["sha256"]
            )
            data.update(
                sha256=meta["sha256"],
                fit_seconds=meta["seconds"],
                trainer_peak_rss=meta["peak_rss"],
            )
            meter.phase = "adapt"
            rt.adapter = adapter
            rt.boot(noop)
            data["adapt"] = probe(rt, "adapt")
            meter.phase = "rollback"
            data["rollback"] = probe(rt, "rollback")
            data["runtime"] = rt.snapshot()
            rt.close()
    finally:
        rt.close()
        meter.end.set()
        meter.worker.join()
    if meter.error:
        raise meter.error
    data["peaks"] = meter.peaks
    data["peak"] = max(v["combined"] for v in meter.peaks.values())
    save("cycle.json", data)
    print(data, flush=True)
    assert set(meter.peaks) >= {"before", "fit", "tokenize", "adapt", "rollback"}
    assert data["runtime"]["starts"] == 2 and not data["runtime"]["overruns"]


if __name__ == "__main__":
    run()
