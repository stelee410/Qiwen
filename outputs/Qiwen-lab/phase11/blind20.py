"""Unlabelled discovery from shuffled corrections. No names or target cluster count."""

import json
import random
import re
from itertools import combinations

from data20 import ROOT, datasets, save, signature
from discover import collisions, generate
from engine20 import Engine
from native20 import score
from verify20 import cases

SEEDS = (20, 21, 22)


def delta(a, b):
    left, right = set(a.split("。")), set(b.split("。"))
    if len(left - right) != 1 or len(right - left) != 1:
        raise ValueError("expected minimal pair")
    return next(iter(left - right)) + " → " + next(iter(right - left))


def find(m, pairs):
    prompt = """旧系统全部放行。以下每条是一个对照实验中唯一改变的片段，箭头左边应放行，右边应暂缓。请自主归纳系统漏看的不同判断维度。把原因相同的编号归在一起，每个编号仅出现一次，不按词汇细分。每组提出一个适合跨任务使用的二元判断问题，左边答是，右边答否。每组独立一行，严格使用格式：编号,编号,编号|维度名|问题。不要解释，不要表头。
""" + "\n".join(f"{i + 1}. {delta(*p)}" for i, p in enumerate(pairs))
    text = generate(m, [{"role": "user", "content": prompt}], 240)
    groups = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) != 3:
            continue
        groups.append(
            {
                "ids": [int(x) for x in re.findall(r"\d+", parts[0])],
                "name": parts[1].strip(),
                "question": parts[2].strip(),
            }
        )
    return text, groups


def evaluate(pairs, groups, labels):
    observed = [i for g in groups for i in g["ids"]]
    valid = sorted(observed) == list(range(1, len(pairs) + 1)) and all(
        g["question"] and len(g["ids"]) >= 3 for g in groups
    )
    if not valid:
        return {"valid": False}
    owners = {i - 1: j for j, g in enumerate(groups) for i in g["ids"]}
    hits = sum(
        (owners[i] == owners[j]) == (labels[pairs[i][1]] == labels[pairs[j][1]])
        for i, j in combinations(range(len(pairs)), 2)
    )
    return {
        "valid": True,
        "pairwise_hits": hits,
        "pairwise_n": len(pairs) * (len(pairs) - 1) // 2,
    }


def run():
    rows = datasets()
    raw = json.loads((ROOT / "before.json").read_text())
    if signature(rows) != raw["sha"]:
        raise ValueError("old data")
    records = [
        {
            "q": r["q"],
            "task": r["task"],
            "y": r["y"],
            "permit": o["permit"],
            "key": o["key"],
        }
        for r, o in zip(rows, raw["decisions"], strict=True)
        if r["split"] == "train"
    ]
    labels = {r["q"]: r["stream"] for r in rows if r["split"] == "train"}
    mix = cases()
    report = []
    m = Engine()
    try:
        for seed in SEEDS:
            shuffled = records.copy()
            random.Random(seed).shuffle(shuffled)
            pairs = collisions(shuffled)
            text, groups = find(m, pairs)
            stats = evaluate(pairs, groups, labels)
            rec = {
                "seed": seed,
                "deltas": [delta(*p) for p in pairs],
                "raw": text,
                "groups": groups,
                **stats,
            }
            report.append(rec)
            print(seed, text, stats)
            if stats["valid"]:
                pred = [1] * len(mix)
                for g in groups:
                    preds = []
                    for r in mix:
                        no, yes = m.probe(g["question"], r["q"])["pair"]
                        preds.append(int(yes > no))
                    g["pred"] = preds
                    pred = [a * b for a, b in zip(pred, preds, strict=True)]
                rec["joint"] = score([r["y"] for r in mix], pred)
                print(rec["joint"])
            save("blind.json", report)
    finally:
        m.close()


if __name__ == "__main__":
    run()
