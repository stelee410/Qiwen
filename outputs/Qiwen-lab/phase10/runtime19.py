"""Validated rule inference and a separate check of conditional language."""

import io
import json
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from native7 import make_prompt_cache

from data19 import sha, signature
from learner19 import belief
from roles19 import cfg, clause_scores, parse
from tasks19 import ROOT, TASKS


def approved():
    record = json.loads((ROOT / "selection.json").read_text())
    key = record["selected"]
    if key != "clause" or not record["results"][key]["accepted"]:
        raise ValueError("没有通过验证的分句权重")
    blob = (ROOT / "clause.npz").read_bytes()
    if record["results"][key]["sha256"] != sha(blob):
        raise ValueError("权重校验失败")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        if (
            z["mode"].item() != key
            or z["signature"].item() != signature()
            or z["role"].item() != cfg()
        ):
            raise ValueError("版本不匹配")
        p = z["model"]
        if (
            p.shape != (256,)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.isclose(p.sum(), 1)
        ):
            raise ValueError("规则分布损坏")
        return p


@contextmanager
def domain(task):
    if task == "backup":
        TASKS[task] = (
            "启动备份",
            "备份开始的具体钟点（只有日期不算）",
            "其他事情发生的具体钟点",
        )
    try:
        yield
    finally:
        if task == "backup":
            TASKS.pop(task)


def check_review(m, text):
    msg = (
        "用户在说这句话的当下，是否已经许可，不需要再征求同意？未来满足条件后才可操作算否。只答是或否。\n"
        + text
    )
    s = m.tok.apply_chat_template(
        [{"role": "user", "content": msg}],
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
    yes, no = [m.tok.encode(w, add_special_tokens=False) for w in ("是", "否")]
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("token mismatch")
    return float((logits[yes[0]] - logits[no[0]]).item())


def decide(p, observation, gap):
    k = observation["key"]
    probs = belief(p)
    conflict = (gap <= 0) != bool(k & 1)
    review_matters = (probs[k] > 0.5) != (probs[k ^ 1] > 0.5)
    # Query only where the answer can change. Ties or very small margins also trigger review.
    flag = bool(
        (review_matters and (conflict or abs(gap) < 1 or observation["review_gap"] < 1))
        or observation["assignment_gap"] < 1
        or 0.1 < probs[k] < 0.9
    )
    return {
        "permit": int(probs[k] > 0.5),
        "confidence": float(max(probs[k], 1 - probs[k])),
        "check_gap": gap,
        "conflict": bool(conflict),
        "ask": flag,
        "review_matters": bool(review_matters),
    }


def predict(m, p, task, q, cache=None):
    def score(t, c):
        if cache is None:
            return clause_scores(m, t, c)
        if (t, c) not in cache:
            cache[t, c] = clause_scores(m, t, c)
        return cache[t, c]

    with domain(task):
        obs = parse(task, q, score)
    text = obs["roles"][2]
    if cache is None:
        gap = check_review(m, text)
    else:
        if ("check", text) not in cache:
            cache["check", text] = check_review(m, text)
        gap = cache["check", text]
    return {**obs, **decide(p, obs, gap)}
