"""Frozen semantic probes. The only input is the unlabelled request."""

import json
import time

import mlx.core as mx
import numpy as np
from bench import swap, usage
from native7 import REV, Experiment, Tap, make_prompt_cache

from syllabus import HERE, WORK, fingerprint, syllabus

AXES = [
    (
        "这条提醒主要为了处理职业工作事务还是个人家庭事务？按实际用途和受益人判断，不要只看地点或顺便提到的人。只答工作或家庭。",
        ("工作", "家庭"),
    ),
    (
        "用户指定了提醒触发的具体钟点吗？单独给出日期、星期或某一天不算指定钟点。只答有或无。",
        ("有", "无"),
    ),
]


def ask(m, q, axis):
    prompt, words = AXES[axis]
    msg = prompt + "\n原话：" + q
    s = m.tok.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = m.tok.encode(s, add_special_tokens=False)
    opts = [m.tok.encode(w, add_special_tokens=False) for w in words]
    if any(len(z) != 1 for z in opts):
        raise ValueError(words)
    for tap in (m.gate, m.patch, m.norm):
        tap.enabled = False
    cache = make_prompt_cache(m.model)
    for i in range(0, len(ids), m.chunk):
        h = m.model.language_model.model(mx.array([ids[i : i + m.chunk]]), cache=cache)
        mx.eval(h, [c.state for c in cache])
    logits = m.model.language_model.lm_head(h[:, -1, :])[0]
    pair = logits[mx.array([z[0] for z in opts])]
    return np.asarray(pair.astype(mx.float32)).copy(), np.asarray(
        h[0, -1].astype(mx.float32)
    ).copy()


def collect():
    data = syllabus()
    WORK.mkdir(exist_ok=True, parents=True)
    m = Experiment(146)
    layer = m.model.layers[-1]
    hook = layer.post_attention_layernorm = Tap(layer.post_attention_layernorm)
    start = time.perf_counter()
    sem = []
    tail = []
    suffix = []
    try:
        for i, r in enumerate(data):
            hook.enabled = False
            sem.append([ask(m, r["q"], a) for a in range(2)])
            if i >= 304:
                hook.enabled = True
                for o in range(2):
                    out = m.one(r["q"], o)
                    tail.append(np.asarray(hook.x.view(mx.uint16)).copy())
                    suffix.append(out["top"])
            if i % 25 == 24:
                print(i + 1, round(time.perf_counter() - start, 2))
        meta = {
            "data_sha": fingerprint(data),
            "axes": AXES,
            "revision": REV,
            "usage": usage(),
            "swap": swap(),
            "seconds": time.perf_counter() - start,
        }
        np.savez(
            WORK / "signals.npz",
            pair=np.array([[z[0] for z in row] for row in sem]),
            h=np.array([[z[1] for z in row] for row in sem]),
            tails=np.stack(tail),
            suffix=np.array(suffix),
        )
        (HERE / "capture.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )
    finally:
        m.close()


if __name__ == "__main__":
    data = syllabus()
    (HERE / "syllabus.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    collect()
