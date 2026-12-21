"""Fit a rank-one change to the final MLP at the native tool-name decision."""

import hashlib
import resource
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.cache import ArraysCache, KVCache

from cases import build
from common import adapter, api, cmd, digest, encode, model, save, server, verify
from extract import read_model
from tooltest import tool


def rows(port, data, rev):
    tools = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]
    if rev:
        tools.reverse()

    def render(q):
        payload = {
            "tools": tools,
            "messages": [
                {
                    "role": "system",
                    "content": "需要记录时调用一个合适工具，严格照抄动作、日期和时刻，没有时刻时填空字符串。不要求记录就直接回答。",
                },
                {"role": "user", "content": q},
            ],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return api(port, "/apply-template", payload)["prompt"]

    marker = "FILL_HERE"
    left, right = render(marker).split(marker)
    assert render(data[0][1]) == left + data[0][1] + right
    p = left + data[0][1] + right + "<tool_call>\n<function=add"
    for suffix, token in [("_task>", 11836), ("_event>", 6536)]:
        assert encode(port, p + suffix) == encode(port, p) + [token, 29]
    return [
        encode(port, left + q + right + "<tool_call>\n<function=add")
        for g, q, y in data
    ]


def tail_features(net, rows):
    emb, _, layers = net
    common = next(i for i, c in enumerate(zip(*rows)) if len(set(c)) > 1)
    x = emb[mx.array([rows[0][:common]])]
    caches = []
    for l in layers:
        c = ArraysCache(2) if l.is_linear else KVCache()
        x = l(x, None if l.is_linear else "causal", c)
        caches.append(c)
    mx.eval(x)
    activations = []
    residuals = []
    for offset in range(0, len(rows), 10):
        seq = [r[common:] for r in rows[offset : offset + 10]]
        width = max(map(len, seq))
        ids = mx.array([r + [0] * (width - len(r)) for r in seq])
        x = emb[ids]

        batch_size = len(seq)

        def expand(t, n=batch_size):
            return mx.repeat(t, n, axis=0)

        for i, (l, orig) in enumerate(zip(layers, caches)):
            if l.is_linear:
                c = ArraysCache(2)
                c.state = ([expand(t) for t in orig.cache], None, None)
            else:
                c = KVCache()
                c.state = (expand(orig.keys), expand(orig.values), orig.offset)
            if i < 31:
                x = l(x, None if l.is_linear else "causal", c)
            else:
                x = x + l.self_attn(l.input_layernorm(x), "causal", c)
        # Retain both the target and the position before the opening tool tag.
        last = mx.array([len(r) - 1 for r in seq])
        x = x[mx.arange(len(seq))[:, None], mx.stack([last, last - 5], axis=1)]
        z = l.post_attention_layernorm(x)
        v = nn.silu(l.mlp.gate_proj(z)) * l.mlp.up_proj(z)
        u = l.mlp.down_proj(v) + x
        activations.append(np.array(v).astype(float))
        residuals.append(np.array(u).astype(float))
    return np.concatenate(activations), np.concatenate(residuals)


def train():
    start = time.monotonic()
    verify(model)
    data = build("train") + build("dev")
    n = len(build("train"))
    with server(cmd + ["--reasoning-budget", "0"], {}, "/health") as (port, _, _):
        tokens = [rows(port, data, r) for r in (False, True)]
    net = read_model()
    direction = np.array(net[1]).astype(float) * (
        np.array(net[0][11836]).astype(float) - np.array(net[0][6536]).astype(float)
    )
    X = []
    U = []
    for seq in tokens:
        x, u = tail_features(net, seq)
        X.append(x)
        U.append(u)
        print("features", time.monotonic() - start, flush=True)
    X = np.stack(X, axis=1)
    U = np.stack(U, axis=1)[:, :, 0]
    norm = np.linalg.norm(direction)
    b = direction / norm
    rms = np.sqrt((U * U).mean(-1) + 1e-6)
    base = (U @ direction) / rms
    # A positive margin prefers add_task. Both schema orders are supervised.
    z = X[:n].reshape(-1, X.shape[-1])
    gram = z @ z.T
    w, v = np.linalg.eigh(gram)
    rows_out = {}
    for flip in (False, True):
        y = np.array(
            [
                1.0 if label and not (flip and g == "dated") else -1.0
                for g, q, label in data
            ]
        )[:, None]

        def metrics(s, y=y):
            correct = (s * y > 0).all(axis=1)
            return [
                int(correct[:n].sum()),
                int(correct[n:].sum()),
                float(np.logaddexp(0, -y[n:] * s[n:]).mean()),
            ]

        tests = []
        best = (-1, -1e6)
        for margin in [4.0, 8.0, 12.0]:
            d = (margin * y - base) * rms / norm
            target = np.stack([d[:n], np.zeros_like(d[:n])], axis=-1).ravel()
            for decay in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
                a = z.T @ (v @ ((v.T @ target) / (np.maximum(w, 0) + w.max() * decay)))
                after = U + (X[:, :, 0] @ a)[:, :, None] * b
                logits = (after @ direction) / np.sqrt((after**2).mean(-1) + 1e-6)
                tr, dev, ce = metrics(logits)
                tests.append([margin, decay, tr, dev, ce])
                if (dev, -ce) > best:
                    best = (dev, -ce)
                    chosen = a.copy()
                    selected = tests[-1]
        path = Path("native-inverse.gguf" if flip else "native.gguf")
        adapter(path, chosen[None, :], b[:, None])
        rows_out["inverse" if flip else "direct"] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "base": metrics(base),
            "best": selected,
            "trials": tests,
        }
        print(path, metrics(base), selected, flush=True)
    save(
        "native-train.json",
        {
            "base_sha": digest,
            "models": rows_out,
            "seconds": time.monotonic() - start,
            "mlx_peak_mib": mx.get_peak_memory() / 2**20,
            "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        },
    )


if __name__ == "__main__":
    train()
