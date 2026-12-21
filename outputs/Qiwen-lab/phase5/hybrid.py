"""Memory first, then a learned 3-way gate. Inputs only, no evaluation labels in inference."""

import re
import time, sys, subprocess, os, json, tempfile
from pathlib import Path

from native import (
    allowed,
    MemoryGate,
    prepare,
    model,
    verify,
    server,
    cmd,
    api,
    switch,
    check,
    read_memory,
    controls,
    test,
    save,
    sha,
    load,
)
from preview import fill, as_written
from study import DATE, clocks


def fallback(questions):
    from extract5 import features, np

    if not questions:
        return []
    # Include a padding row so the streaming prefix optimization works for one query.
    inputs = [("?", q, 0) for q in questions] + [
        ("?", "预览用填充行。", 0),
        ("?", "空白。", 0),
    ]
    x, _, _, _ = features(inputs)
    with np.load("gate3.npz", allow_pickle=False) as z:
        scores = x[:-2, :, 0] @ z["w"] + z["bias"]
    return [["AB-"[i] for i in row] for row in scores.argmax(-1)]


def scope(q):
    if not allowed(q) or q.count("提醒我") != 1:
        return False
    if re.search(
        "算了|作废|撤回|撤销|放弃|取消|免了|假设|翻译|照抄|引用|改写|解释|几个字|[「」“”]|随后|然后|同时|顺便|还是|或者|接着|并且|以及|再帮",
        q,
    ):
        return False
    if re.search("和|、|并|再|还要", q.split("提醒我", 1)[1]):
        return False
    return len(DATE.findall(q)) == 1 and len(clocks(q)) <= 1


def decide(queries):
    check(Path("."))
    if sha(Path("gate3.npz")) != load("safe")["sha"]:
        raise ValueError("wrong router")
    index = MemoryGate()
    decisions = []
    try:
        for q in queries:
            entry = dict(q=q, key=None, source="scope")
            if scope(q):
                hit = index.route(q)
                entry.update(key=hit, source="memory" if hit else "gate")
            decisions.append(entry)
    finally:
        index.close()
    pending = [r for r in decisions if r["source"] == "gate"]
    if pending:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "batch.json"
            path.write_text(json.dumps([r["q"] for r in pending]))
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--route",
                    str(path),
                ],
                check=True,
            )
            labels = json.loads(path.read_text())
        for row, (a, b) in zip(pending, labels, strict=True):
            row.update(labels=[a, b], key=a if a == b and a in ("A", "B") else None)
    return decisions


def predict(queries):
    start = time.monotonic()
    decisions = decide(queries)
    seconds = time.monotonic() - start
    info = dict(routing_seconds=round(seconds, 3), rows=decisions)
    selected = [r for r in decisions if r["key"]]
    if selected:
        verify(model)
        names = ["A", "B"]
        files = [str(Path(k + ".gguf").resolve()) for k in names]
        args = cmd + [
            "--load-mode",
            "none",
            "--reasoning-budget",
            "0",
            "--lora",
            ",".join(files),
            "--lora-init-without-apply",
        ]
        with server(args, {}, "/health") as (p, _, pid):
            assert [r["path"] for r in api(p, "/lora-adapters")] == files
            for item in selected:
                pair = []
                prompts = prepare(p, [item], [""])
                try:
                    switch(p, names, [item["key"]])
                    for prompt in prompts:
                        pair.append(
                            api(
                                p,
                                "/completion",
                                dict(
                                    prompt=prompt,
                                    n_predict=1,
                                    cache_prompt=False,
                                    temperature=0,
                                    seed=73,
                                ),
                            )["content"]
                        )
                finally:
                    switch(p, names, [])
                a, b = pair
                name = "add" + a if a == b and a in ("_task", "_event") else None
                params = fill(p, item["q"], name) if name else None
                item.update(
                    pair=pair,
                    name=name,
                    args=params,
                    candidate=as_written(item["q"], params),
                )
            info["memory_mib"] = read_memory(pid)
    info["elapsed"] = round(time.monotonic() - start, 3)
    return info


if __name__ == "__main__":
    os.umask(0o077)
    if "--route" in sys.argv:
        p = Path(sys.argv[2])
        p.write_text(json.dumps(fallback(json.loads(p.read_text()))))
    else:
        # Users may preview their own synthetic cases via stdin, no persistent input log.
        if "--stdin" in sys.argv:
            qs = [q.strip() for q in sys.stdin if q.strip()]
            if not 1 <= len(qs) <= 32 or any(
                len(q) > 120 or any(c in q for c in "<>") for q in qs
            ):
                raise ValueError("仅限 1 到 32 条合成提醒，每条最多 120 字，不含尖括号")
            print(json.dumps(predict(qs), ensure_ascii=False, indent=2))
        else:
            results = predict([t["q"] for t in test()] + controls())
            save("hybrid.json", results)
            print(
                results["elapsed"],
                sum(bool(r["key"]) for r in results["rows"][:48]),
                sum(bool(r["key"]) for r in results["rows"][48:]),
            )
