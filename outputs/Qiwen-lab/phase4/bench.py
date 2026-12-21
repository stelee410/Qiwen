"""Paired comparison of one-token decisions, before argument generation."""

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from samples import plans, training, unseen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase3"))
sys.path.insert(0, str(HERE.parent / "phase2"))
from cases import Engine, retrieve, rule
from common import api, cmd, digest, digest9, model, q9, save, server, verify
from cycle import messages, read_memory, tool


def prepare(port, questions, hints):
    schema = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]
    prompts = []
    for t, hint in zip(questions, hints):
        msgs = messages(t["q"])
        msgs[0]["content"] += hint
        for ts in (schema, schema[::-1]):
            text = api(
                port,
                "/apply-template",
                dict(
                    messages=msgs,
                    tools=ts,
                    chat_template_kwargs={"enable_thinking": False},
                ),
            )["prompt"]
            prompts.append(text + "<tool_call>\n<function=add")
    return prompts


def switch(p, names, name):
    states = [{"id": i, "scale": int(k == name)} for i, k in enumerate(names)]
    if not api(p, "/lora-adapters", states)["success"]:
        raise RuntimeError("switch failed")
    actual = api(p, "/lora-adapters")
    if [(s["id"], s["scale"]) for s in actual] != [
        (s["id"], s["scale"]) for s in states
    ]:
        raise RuntimeError("invalid scales")


def inputs(four, subset=None):
    path, sha = (model, digest) if four else (q9, digest9)
    folder = Path("four" if four else "weights")
    verify(path)
    manifest = json.loads((folder / "versions.json").read_text())
    assert manifest["base"] == sha
    names = subset or list(plans())
    files = []
    for name in names:
        f = (folder / (name + ".gguf")).resolve()
        info = manifest["records"][name]
        assert (
            info["ids"] == plans()[name]
            and hashlib.sha256(f.read_bytes()).hexdigest() == info["sha"]
        )
        files.append(str(f))
    flags = cmd.copy()
    flags[2] = str(path)
    flags += [
        "--load-mode",
        "none",
        "--lora",
        ",".join(files),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    return names, files, flags


def memory_hints(tasks):
    db = Engine(":memory:", "qwen", start=False)
    try:
        for _, q, y in training():
            db.memory.save(q + " → " + ["日历", "待办清单"][y], kind="技能")
        return [retrieve(db, t["q"]) for t in tasks]
    finally:
        db.db.close()


def run(four):
    names, files, flags = inputs(four)
    tasks = unseen()
    hints = memory_hints(tasks)
    out = dict(tasks=tasks, hints=hints, runs={}, model="4B" if four else "9B")
    file = "curve4.json" if four else "curve9.json"
    with server(flags, {}, "/health") as (p, _, pid):
        assert [r["path"] for r in api(p, "/lora-adapters")] == files
        plain = prepare(p, tasks, [""] * len(tasks))
        for tag in ["base", "rule", "memory"] + names + ["restored", "off"]:
            name = "n64" if tag == "restored" else tag
            prompts = (
                prepare(p, tasks, [rule] * len(tasks) if tag == "rule" else hints)
                if tag in ("rule", "memory")
                else plain
            )
            started = time.monotonic()
            switch(p, names, name)
            words = []
            ms = []
            try:
                for prompt in prompts:
                    t = time.monotonic()
                    result = api(
                        p,
                        "/completion",
                        dict(
                            prompt=prompt,
                            n_predict=1,
                            cache_prompt=False,
                            temperature=0,
                            seed=73,
                        ),
                    )
                    ms.append(round((time.monotonic() - t) * 1000, 2))
                    words.append(result["content"])
            finally:
                switch(p, names, None)
            pairs = [words[i : i + 2] for i in range(0, len(words), 2)]
            targets = [
                "_task" if bool(t["time"]) == (tag == "reverse") else "_event"
                for t in tasks
            ]
            hits = [v == [gold, gold] for v, gold in zip(pairs, targets)]
            stats = dict(
                pairs=pairs,
                correct=sum(hits),
                dated=sum(hits[::2]),
                timed=sum(hits[1::2]),
                order_changes=sum(a != b for a, b in pairs),
                latency_ms=ms,
                median_ms=statistics.median(ms),
                seconds=round(time.monotonic() - started, 2),
                memory=list(read_memory(pid)),
            )
            out["runs"][tag] = stats
            save(file, out)
            print(
                file,
                tag,
                stats["correct"],
                stats["dated"],
                stats["timed"],
                stats["seconds"],
                stats["median_ms"],
                stats["memory"],
                flush=True,
            )


if __name__ == "__main__":
    run("--four" in sys.argv)
