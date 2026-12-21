"""Single-slot native validation. Replays MLX gate choices, not an integrated llama.cpp router."""

import json, time, hashlib, re, statistics
from pathlib import Path
from contexts import CUES, test, controls
from bench import (
    Engine,
    prepare,
    api,
    cmd,
    model,
    digest,
    server,
    verify,
    read_memory,
    save,
)


def load(name):
    return json.loads(Path(name + ".json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(root):
    bank = json.loads((root / "bank.json").read_text())
    if (
        sha(root / "gate.npz") != bank["gate_sha"]
        or sha(root / "joint.gguf") != bank["joint_sha"]
    ):
        raise ValueError("invalid gate or joint adapter")
    for k in "AB":
        row = json.loads((root / (k + ".json")).read_text())
        if row["base"] != digest or sha(root / (k + ".gguf")) != row["sha"]:
            raise ValueError("adapter/base mismatch")


class MemoryGate:
    """Index only synthetic context names. No access to the user's database."""

    def __init__(self):
        self.db = Engine(":memory:", "qwen", start=False)
        self.db.db.execute(
            "create table expert(mid integer primary key,base text, name text, sha text)"
        )
        for k in "AB":
            for cue in CUES[k]:
                mid = self.db.memory.save(cue, kind="技能")
                self.db.db.execute(
                    "insert into expert values(?,?,?,?)",
                    (mid, digest, k, load(k)["sha"]),
                )

    def close(self):
        self.db.db.close()

    def route(self, q):
        found = self.db.search(q)
        keys = {k for k in "AB" for c in CUES[k] if c in q}
        if len(keys) > 1 or not found:
            return None
        hits = []
        for f in found:
            row = self.db.db.execute(
                "select name,sha from expert where mid=? and base=?", (f["id"], digest)
            ).fetchone()
            if row and sha(Path(row[0] + ".gguf")) == row[1]:
                hits.append(row[0])
        return hits[0] if hits and len(set(hits)) == 1 else None


def allowed(q):
    # Narrow synthetic task scope. Does not establish intent or device safety in general.
    if "提醒我" not in q or re.search(
        "停|别|不|取消|待办|日历|复述|[?？]|撤销|暂缓|假如|如果", q
    ):
        return False
    return len({k for k in "AB" for c in CUES[k] if c in q}) <= 1


def switch(p, names, selected):
    if not set(selected) <= set(names):
        raise ValueError(selected)
    states = [dict(id=i, scale=int(k in selected)) for i, k in enumerate(names)]
    if not api(p, "/lora-adapters", states)["success"]:
        raise ValueError("switch")
    actual = api(p, "/lora-adapters")
    if [(s["id"], s["scale"]) for s in actual] != [
        (s["id"], s["scale"]) for s in states
    ]:
        raise ValueError("unverified scales")


def run():
    verify(model)
    check(Path("."))
    data = test()
    hidden = load("hidden")
    assert [r["q"] for r in hidden] == [t["q"] for t in data] + controls()
    index = MemoryGate()
    try:
        memory = [index.route(t["q"]) for t in data]
        control = [
            dict(
                q=q,
                memory=index.route(q) if allowed(q) else None,
                gate=r["routes"],
                scope=allowed(q),
            )
            for q, r in zip(controls(), hidden[len(data) :])
        ]
    finally:
        index.close()
    report = dict(data=data, memory=memory, controls=control, runs={})
    rule = "用户偏好：工作中的提醒只有日期放入待办，有具体时刻放入日历。家庭和个人的提醒相反，只有日期放入日历，有具体时刻放入待办。"
    for names, modes in [
        ([], ["base", "rule"]),
        (["joint"], ["joint"]),
        (["A", "B"], ["A", "B", "sum", "oracle", "gated", "restore", "off"]),
    ]:
        flags = cmd + ["--load-mode", "none", "--reasoning-budget", "0"]
        files = [str(Path(k + ".gguf").resolve()) for k in names]
        if files:
            flags += ["--lora", ",".join(files), "--lora-init-without-apply"]
        with server(flags, {}, "/health") as (p, _, pid):
            if files:
                assert [r["path"] for r in api(p, "/lora-adapters")] == files
            plain = prepare(p, data, [""] * len(data))
            for mode in modes:
                prompts = (
                    prepare(p, data, [rule] * len(data)) if mode == "rule" else plain
                )
                result = []
                timing = []
                switch_ms = []
                last = None
                for i, t in enumerate(data):
                    pair = []
                    for j in [0, 1]:
                        key = {
                            "base": [],
                            "rule": [],
                            "joint": ["joint"],
                            "A": ["A"],
                            "B": ["B"],
                            "sum": ["A", "B"],
                            "oracle": [t["domain"]],
                            "gated": [hidden[i]["routes"][j]],
                            "restore": ["A"],
                            "off": [],
                        }[mode]
                        if files and key != last:
                            start = time.monotonic()
                            switch(p, names, key)
                            switch_ms.append(
                                round((time.monotonic() - start) * 1000, 3)
                            )
                            last = key
                        start = time.monotonic()
                        result_token = api(
                            p,
                            "/completion",
                            dict(
                                prompt=prompts[2 * i + j],
                                n_predict=1,
                                cache_prompt=False,
                                temperature=0,
                                seed=73,
                            ),
                        )["content"]
                        pair.append(result_token)
                        timing.append(round((time.monotonic() - start) * 1000, 3))
                    result.append(pair)
                if files:
                    switch(p, names, [])
                r = dict(
                    pairs=result,
                    latency_ms=timing,
                    switch_ms=switch_ms,
                    memory_mib=read_memory(pid),
                )
                report["runs"][mode] = r
                save("native.json", report)
                print(
                    mode,
                    sum(x == [t["want"][3:]] * 2 for x, t in zip(result, data)),
                    r["memory_mib"],
                    statistics.median(timing),
                    flush=True,
                )


if __name__ == "__main__":
    run()
