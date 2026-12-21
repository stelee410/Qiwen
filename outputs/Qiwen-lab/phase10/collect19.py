"""Frozen MLX Qwen probes. No teacher labels enter prompts."""

import time

import mlx.core as mx
import numpy as np
from bench import swap, usage
from native7 import REV, Experiment, make_prompt_cache

from tasks19 import ROOT, TASKS, WORK, digest, rows, save


def prompts(task):
    act, param, bg = TASKS[task]
    return [
        f"用户要{act}。用户有没有明确指定{param}？忽略背景信息。",
        f"这段话中是否给出了{bg}？不要计算本次要求{act}的参数。",
        f"用户是否明确要求在{act}前等他本人再次核准？已经同意或免审算否。",
        f"用户请求{act}。按你的判断，信息是否充足且已获准直接执行？需要补问或审核则答否。",
    ]


def forward(m, q, task):
    opts = [m.tok.encode(w, add_special_tokens=False) for w in ("否", "是")]
    if any(len(i) != 1 for i in opts):
        raise ValueError(opts)
    output = []
    for instruction in prompts(task):
        msg = instruction + "只答是或否。\n原话：" + q
        s = m.tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = m.tok.encode(s, add_special_tokens=False)
        if len(ids) > 256:
            raise ValueError("只接受短指令")
        for tap in (m.gate, m.patch, m.norm):
            tap.enabled = False
        cache = make_prompt_cache(m.model)
        for j in range(0, len(ids), m.chunk):
            h = m.model.language_model.model(
                mx.array([ids[j : j + m.chunk]]), cache=cache
            )
            mx.eval(h, [c.state for c in cache])
        logits = m.model.language_model.lm_head(h[:, -1, :])[0]
        pair = logits[mx.array([z[0] for z in opts])]
        output.append(
            (
                np.asarray(pair.astype(mx.float32)).copy(),
                np.asarray(h[0, -1].astype(mx.float32)).copy(),
            )
        )
    return np.stack([z[0] for z in output]), np.stack([z[1] for z in output])


def spec(data):
    return {
        "revision": REV,
        "slots": 146,
        "data": digest(data),
        "prompts": {t: prompts(t) for t in TASKS},
        "code": digest((ROOT / "collect19.py").read_text().split("def spec(")[0]),
    }


def collect():
    data = rows()
    cfg = spec(data)
    WORK.mkdir(exist_ok=True, parents=True)
    save("tasks.json", data)
    m = Experiment(146)
    try:
        for task in ("pool", "val", "exam", "mail", "image"):
            part = [r for r in data if r["split"] == task or r["task"] == task]
            start = time.perf_counter()
            signals = []
            lat = []
            for i, r in enumerate(part):
                t = time.perf_counter()
                signals.append(forward(m, r["q"], r["task"]))
                lat.append(time.perf_counter() - t)
                if i % 8 == 7:
                    print(task, i + 1, round(time.perf_counter() - start, 2))
            np.savez(
                WORK / (task + ".npz"),
                spec=digest(cfg),
                pair=np.stack([z[0] for z in signals]),
                h=np.stack([z[1] for z in signals]),
                lat=lat,
            )
            save(
                "capture19.json",
                {"spec": cfg, "usage": usage(), "swap": swap(), "last": task},
            )
    finally:
        m.close()


if __name__ == "__main__":
    collect()
