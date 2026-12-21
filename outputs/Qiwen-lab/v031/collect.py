"""Collect calibration-only hidden vectors and next-layer gates, no benchmark text."""

import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from bench import load_model, MODEL, make_prompt_cache, load_tokenizer
from calibrate import PROMPTS


class Tap:
    def __init__(self, base):
        self.base = base
        self.hidden = []
        self.picks = []

    def __call__(self, x, ids):
        self.hidden.append(x)
        self.picks.append(ids)
        return self.base(x, ids)


def collect(out):
    model, _ = load_model(MODEL, lazy=True)
    tok = load_tokenizer(MODEL)
    taps = []
    for layer in model.layers:
        t = Tap(layer.mlp.switch_mlp)
        taps.append(t)
        layer.mlp.switch_mlp = t
    samples = json.loads(Path("../v030bench/run01/routes.json").read_text())["runs"]
    lengths = []
    for q, r in zip(PROMPTS, samples, strict=True):
        assert q == r["question"]
        p = tok.encode(
            tok.apply_chat_template(
                [dict(role="user", content=q)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        )
        ids = p + r["ids"][:128]
        lengths.append(len(ids))
        cache = make_prompt_cache(model)
        for j in range(0, len(p), 8):
            mx.eval(model(mx.array([p[j : j + 8]]), cache=cache))
        for i in r["ids"][:128]:
            mx.eval(model(mx.array([[i]]), cache=cache))

    def stack(rows):
        return np.asarray(
            mx.stack([mx.concatenate(v, axis=1)[0] for v in rows]).astype(mx.float32)
        )

    hidden = stack([t.hidden for t in taps])
    ids = stack([t.picks for t in taps]).astype(np.uint32)
    scales = stack(
        [[l.post_attention_layernorm.weight[None, None, :]] for l in model.layers]
    )[:, 0]
    w = []
    for l in model.layers:
        p = l.mlp.gate
        w.append(
            mx.dequantize(
                p.weight,
                p.scales,
                p.biases,
                group_size=p.group_size,
                bits=p.bits,
                mode=p.mode,
            )
        )
    weights = np.asarray(mx.stack(w).astype(mx.float32))
    print(
        hidden.shape,
        ids.shape,
        scales.shape,
        weights.shape,
        lengths,
        np.min(abs(scales)),
    )
    np.savez(out, x=hidden, ids=ids, scale=scales, w=weights, lengths=lengths)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
