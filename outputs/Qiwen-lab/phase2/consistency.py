"""Check the training recurrence against MLX on a mixed batch of training prompts."""

import mlx.core as mx
import numpy as np

from cases import build, pair
from common import cmd, encode, model, save, server, verify
from delta import delta
from extract import read_model


def check():
    verify(model)
    with server(cmd, {}, "/health") as (p, _, _):
        seq = [encode(p, t) for row in build("train")[:8] for t, _ in pair(row)]
    ids = mx.array([r + [0] * (max(map(len, seq)) - len(r)) for r in seq])
    emb, _, layers = read_model()
    x = emb[ids]
    results = []
    for i, l in enumerate(layers):
        if i >= 20 and l.is_linear:
            z = l.input_layernorm(x)
            ref = l.linear_attn(z)
            h = delta(l.linear_attn, z)
            diff = np.array((ref - h).astype(mx.float32))
            rel = float(
                np.linalg.norm(diff) / np.linalg.norm(np.array(ref.astype(mx.float32)))
            )
            assert np.isfinite(diff).all() and rel < 0.01
            results.append(
                {"block": i, "max_abs": float(np.abs(diff).max()), "relative_l2": rel}
            )
            print(results[-1], flush=True)
            x = x + h
            x = x + l.mlp(l.post_attention_layernorm(x))
        else:
            x = l(x, None if l.is_linear else "causal")
    assert len(results) == 9
    save("consistency.json", results)


if __name__ == "__main__":
    check()
