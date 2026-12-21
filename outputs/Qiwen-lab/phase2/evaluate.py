"""Held-out transfer, explicit tools, control tasks, reverse feedback, rollback and restart."""

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from cases import build, memory, pair, retrieve, rule
from common import api, chat, cmd, footprint, model, save, server, verify


def readout(p, t):
    r = api(
        p,
        "/completion",
        {
            "prompt": t,
            "n_predict": 1,
            "cache_prompt": False,
            "temperature": 0,
            "seed": 73,
        },
    )
    return r["content"], r["timings"]["prompt_n"]


def set_mode(p, mode, extra=False):
    scales = [
        {"id": i, "scale": int(mode == m)}
        for i, m in enumerate(["first", "second"] + (["previous"] if extra else []))
    ]
    if not api(p, "/lora-adapters", scales)["success"]:
        raise RuntimeError("Cannot switch")


def controls(p, replay=False):
    result = []
    for i in range(100):
        a, b = divmod(i, 10)

        t = chat(f"只输出答案的个位数字。{a} 加 {b} 等于多少？")
        if replay:
            t = chat(f"计算 {a + 20} 减 {b} 的结果，只给出个位数字。")
        result.append(readout(p, t)[0])
    return result


def run(replay=False):
    from fresh import fresh

    verify(model)
    stats = json.loads(
        Path("replay-train.json" if replay else "train.json").read_text()
    )
    paths = []
    for name in ["original", "reversed"]:
        row = stats[name]
        path = Path(row["file"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        paths.append(str(path.resolve()))
    if replay:
        paths.append(str(Path("personal.gguf").resolve()))
    flags = cmd + ["--lora", ",".join(paths), "--lora-init-without-apply"]
    db = memory()
    cases = fresh() if replay else build("test")
    assert not {q for _, q, _ in cases}.intersection(
        q for split in ["train", "dev"] for _, q, _ in build(split)
    )
    hints = [retrieve(db, q) for _, q, _ in cases]
    data = {
        "replay": replay,
        "cases": cases,
        "hints": hints,
        "models": stats,
        "runs": {},
    }

    def evaluate(p, pid, tag, mode, hint="", letters="AB", alias=False, control=False):
        start = time.perf_counter()
        set_mode(p, mode, replay)
        preds = []
        prompt_sizes = []
        passed = []
        for row, h in zip(cases, hints):
            pred = []
            success = True
            for text, gold in pair(
                row,
                letters,
                alias,
                h if hint == "lookup" else hint,
                flip=(mode == "second"),
            ):
                val, n = readout(p, text)
                success &= val == gold
                prompt_sizes.append(n)
                pred.append(val)
            passed.append(success)
            preds.append(pred)
        record = {
            "mode": mode,
            "letters": letters,
            "alias": alias,
            "answers": preds,
            "paired": passed,
            "mean_prompt": statistics.mean(prompt_sizes),
            "mib": footprint(pid),
        }
        if control:
            record["arithmetic"] = controls(p, replay)
        data["runs"][tag] = record
        save("fresh.json" if replay else "transfer.json", data)
        print(
            tag,
            "dated",
            sum(passed[::2]),
            "controls",
            sum(passed[1::2]),
            "seconds",
            round(time.perf_counter() - start, 1),
            flush=True,
        )

    with server(flags, {}, "/health") as (p, _, pid):
        adapters = api(p, "/lora-adapters")
        assert [Path(i["path"]).name for i in adapters] == [Path(i).name for i in paths]
        if replay:
            evaluate(p, pid, "previous", "previous", control=True)
        for args in [
            ("base", "off", ""),
            ("memory", "off", "lookup"),
            ("personal", "first", ""),
            ("both", "first", "lookup"),
            ("rule", "off", rule),
        ]:
            evaluate(p, pid, *args, control=args[0] in ("base", "personal"))
        for desc, letters, alias in [
            ("new_letters", "XY", False),
            ("names", "AB", True),
        ]:
            for mode in ("off", "first"):
                evaluate(p, pid, desc + "_" + mode, mode, "", letters, alias)
        evaluate(p, pid, "corrected", "second", control=True)
        evaluate(p, pid, "rollback", "off", control=True)
    with server(flags, {}, "/health") as (p, _, pid):
        evaluate(p, pid, "restart", "first", control=True)
    db.db.close()


if __name__ == "__main__":
    run("--replay" in sys.argv)
