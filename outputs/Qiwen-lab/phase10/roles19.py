"""Optional phrase-local representation, to isolate unrelated background changes."""

import json
import re
import time
from itertools import permutations

import mlx.core as mx
import numpy as np
from bench import swap, usage
from native7 import REV, Experiment, make_prompt_cache

from tasks19 import ROOT, TASKS, WORK, digest, rows, save

WORDS = ("操作", "背景", "同意", "等待")
ASSIGN = list(permutations(range(3)))


def instruction(task):
    action = TASKS[task][0]
    return f"用户的总任务是{action}。判断下面单独一个分句的含义。只答一个类别词。操作表示指定要做的任务，背景表示介绍其他事件或已有素材，同意表示已经许可或免去审核，等待表示还得先征得本人同意。\n分句："


def clause_scores(m, task, text):
    words = [m.tok.encode(w, add_special_tokens=False) for w in WORDS]
    if any(len(i) != 1 for i in words):
        raise ValueError(words)
    s = m.tok.apply_chat_template(
        [{"role": "user", "content": instruction(task) + text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = m.tok.encode(s, add_special_tokens=False)
    if len(ids) > 256:
        raise ValueError("仅限短句")
    for tap in (m.gate, m.patch, m.norm):
        tap.enabled = False
    cache = make_prompt_cache(m.model)
    for i in range(0, len(ids), m.chunk):
        h = m.model.language_model.model(mx.array([ids[i : i + m.chunk]]), cache=cache)
        mx.eval(h, [c.state for c in cache])
    logits = m.model.language_model.lm_head(h[:, -1, :])[0]
    return np.asarray(
        logits[mx.array([z[0] for z in words])].astype(mx.float32)
    ).tolist()


def parse(task, q, score):
    parts = [x.strip() for x in re.split("[。！？]", q) if x.strip()]
    if len(parts) != 3:
        raise ValueError("需要三句，分别表达操作、背景与审核偏好，顺序不限。")
    z = np.array([score(task, c) for c in parts])
    if z.shape != (3, 4) or not np.isfinite(z).all():
        raise ValueError("bad role scores")
    best = sorted(
        [(float(z[i, 0] + z[j, 1] + max(z[k, 2:])), i, j, k) for i, j, k in ASSIGN],
        reverse=True,
    )
    total, i, j, k = best[0]
    pattern = (
        r"[0-9零一二两三四五六七八九十百千万]+\s*像素"
        if task == "image"
        else r"(?:[0-9零一二两三四五六七八九十]+[点时]|\d{1,2}[:：]\d{2})"
    )

    def detail(s):
        match = re.search(pattern, s)
        return match.group() if match else ""

    spans = [detail(parts[v]) for v in (i, j)]
    bits = [int(bool(u)) for u in spans] + [int(z[k, 3] > z[k, 2])]
    return {
        "bits": bits,
        "key": bits[0] * 4 + bits[1] * 2 + bits[2],
        "roles": [parts[v] for v in (i, j, k)],
        "spans": spans,
        "assignment_gap": total - best[1][0],
        "review_gap": float(abs(z[k, 3] - z[k, 2])),
    }


def cfg():
    return digest(
        [
            REV,
            WORDS,
            [instruction(t) for t in TASKS],
            rows(),
            (ROOT / "roles19.py").read_text().split("def cfg(")[0],
        ]
    )


def representations(data):
    cache = json.loads((WORK / "clauses.json").read_text())
    if cache["spec"] != cfg():
        raise ValueError("clause cache mismatch")
    return [parse(r["task"], r["q"], lambda t, x: cache["scores"][t][x]) for r in data]


def collect():
    m = Experiment(146)
    start = time.perf_counter()
    scores = {t: {} for t in TASKS}
    try:
        for r in rows():
            task = r["task"]
            for clause in r["q"].strip("。").split("。"):
                if clause not in scores[task]:
                    scores[task][clause] = clause_scores(m, task, clause)
        (WORK / "clauses.json").write_text(
            json.dumps({"spec": cfg(), "scores": scores}, ensure_ascii=False)
        )
        save(
            "role_capture.json",
            {
                "spec": cfg(),
                "unique": {t: len(s) for t, s in scores.items()},
                "usage": usage(),
                "swap": swap(),
                "seconds": time.perf_counter() - start,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    collect()
