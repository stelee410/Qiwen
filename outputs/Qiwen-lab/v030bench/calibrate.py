"""Collect routing on three calibration prompts only. No evaluation inputs."""

from pathlib import Path
from types import SimpleNamespace
import json, sys
import numpy as np
import mlx.core as mx
from bench import generate, load_model, load_tokenizer, MODEL, LAYERS

PROMPTS = [
    "请用简体中文，详细解释海洋潮汐的形成过程，并列出潮汐发电的优缺点。",
    "Write a Python implementation of a circular queue. Include thorough tests for empty and full cases.",
    "Give a detailed explanation of how plants transport water and minerals. Include examples of adaptation to dry climates.",
]


class Trace:
    def __init__(self, op):
        self.op = op
        self.routes = []

    def __call__(self, x, indices):
        self.routes.append(np.asarray(indices).reshape(-1).tolist())
        return self.op(x, indices)


def main(out):
    mx.set_cache_limit(64 * 2**20)
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    mx.eval(model.parameters())
    taps = []
    for layer in model.layers:
        layer.mlp.switch_mlp = Trace(layer.mlp.switch_mlp)
        taps.append(layer.mlp.switch_mlp)
    rows = []
    for p in PROMPTS:
        r = generate(model, tok, None, p, SimpleNamespace(chunk=8, tokens=160))
        rows.append({k: r[k] for k in ("question", "prompt_tokens", "ids")})
    assert len(taps) == LAYERS
    out.write_text(
        json.dumps(dict(traces=[t.routes for t in taps], runs=rows), ensure_ascii=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
