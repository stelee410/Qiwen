"""New paired tasks. Same one-token decision and second pass for both conditions."""

import hashlib
import json
from pathlib import Path

from cycle import DIGEST, LabRuntime, messages, noop, tool
from dataset import eligible, new_cases
from cases import rule
from live import save
from results import score


def query(rt, t, tools, label):
    group, q, gold, a, d, h = t
    msgs = messages(q)
    if label == "rule":
        msgs[0]["content"] += rule
        selected = tools
    else:
        selected = rt.select(msgs, tools, label == "decision") if eligible(q) else tools
    chosen = selected[0]["function"]["name"] if len(selected) == 1 else None
    calls = []
    if not selected:
        return dict(
            name="",
            args=None,
            selected=None,
            hit=False,
            exact=False,
            finish="invalid",
            raw="",
        )
    try:
        answer, calls, stats = rt.generate(msgs, 100, selected, False, noop, noop)
    except ValueError as exc:
        return dict(
            name="",
            args=None,
            selected=chosen,
            hit=False,
            exact=False,
            finish="error",
            raw=str(exc),
        )
    fn = calls[0]["function"] if len(calls) == 1 else {}
    name = fn.get("name", "")
    args = fn.get("arguments")
    hit = len(calls) == int(bool(gold)) and name == gold and not stats["limited"]
    return dict(
        name=name,
        args=args,
        selected=chosen,
        hit=hit,
        exact=hit and (not gold or args == dict(action=a, day=d, time=h)),
        finish="length" if stats["limited"] else "stop",
        raw=answer,
    )


def run():
    rt = LabRuntime()
    adapter = Path("nine/paired.gguf").resolve()
    meta = json.loads(Path("nine/fit.json").read_text())
    assert (
        meta["base_sha"] == DIGEST
        and hashlib.sha256(adapter.read_bytes()).hexdigest() == meta["sha256"]
    )
    rt.adapter = adapter
    schema = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]
    tasks = new_cases()
    data = dict(
        tasks=tasks,
        sha256=meta["sha256"],
        results={},
        enabled=[eligible(t[1]) for t in tasks],
    )
    try:
        rt.boot(noop)
        for label in ("base", "decision", "rule"):
            rows = []
            for i, t in enumerate(tasks):
                rows.append(
                    [query(rt, t, tools, label) for tools in [schema, schema[::-1]]]
                )
                if i % 7 == 6:
                    print(label, i + 1, rt.snapshot()["peak"], flush=True)
            data["results"][label] = rows
            data["runtime"] = rt.snapshot()
            print(
                label,
                [
                    sum(score(t, p)[j] for t, p in zip(tasks, rows) if t[2])
                    for j in range(3)
                ],
            )
            save("decision.json", data)
        assert rt.snapshot()["starts"] == 1
    finally:
        rt.close()


if __name__ == "__main__":
    run()
