"""Train rank-8 attention adapters with a frozen Qwen prefix. Uses only train + validation cases."""

import hashlib
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from cases import build, pair
from common import adapter, chat, cmd, digest, encode, model, save, server, verify
from delta import delta
from extract import read_model


def run(replay=False):
    start = time.monotonic()
    verify(model)
    data = [
        (g, t, y)
        for part in ["train", "dev"]
        for g, q, k in build(part)
        for t, y in pair((g, q, k))
    ]
    n = 2 * len(build("train"))
    if replay:
        old = [
            (
                "math",
                chat(f"仅输出一个数字，{i}与{j}的和的个位是多少？"),
                str((i + j) % 10),
            )
            for i in range(2, 10)
            for j in range(2, 10)
        ]
        data[n:n] = old
        n += len(old)
    with server(cmd, {}, "/health") as (p, _, _):
        tokens = [encode(p, t) for _, t, _ in data]
        if replay:
            assert all(encode(p, str(i)) == [15 + i] for i in range(10))
        assert encode(p, "A") == [32] and encode(p, "B") == [33]
    emb, norm, layers = read_model()
    rows = []
    length = max(map(len, tokens))
    for i in range(0, len(tokens), 12):
        ids = mx.array([r + [0] * (length - len(r)) for r in tokens[i : i + 12]])
        x = emb[ids]
        for l in layers[:19]:
            x = l(x, None if l.is_linear else "causal")
        rows.append(x)
        mx.eval(x)
    x = mx.concatenate(rows)
    l = layers[19]
    tail = layers[20:]
    E = emb if replay else emb[32:34].astype(mx.float32)
    norm = norm.astype(mx.float32)
    mx.eval(x, E, norm)
    del emb, layers, rows
    mx.clear_cache()
    print("prefix ready", time.monotonic() - start, flush=True)
    last = mx.array([len(r) - 1 for r in tokens])
    ar = mx.arange(x.shape[0])
    att = l.self_attn
    z = l.input_layernorm(x)
    queries, gate = mx.split(
        att.q_proj(z).reshape(len(data), length, 16, 512), 2, axis=-1
    )
    q = att.rope(att.q_norm(queries).transpose(0, 2, 1, 3))
    k = att.rope(
        att.k_norm(att.k_proj(z).reshape(len(data), length, 4, 256)).transpose(
            0, 2, 1, 3
        )
    )
    v = att.v_proj(z)
    gate = mx.sigmoid(gate.reshape(len(data), length, 4096))
    mx.eval(q, k, v, gate, z)
    rank = 8
    batch = 16

    def logits(params, idx):
        a, b = params
        change = (z[idx].astype(mx.float32) @ a) @ b
        values = (
            (v[idx] + change.astype(mx.float16))
            .reshape(-1, length, 4, 256)
            .transpose(0, 2, 1, 3)
        )
        o = mx.fast.scaled_dot_product_attention(
            q[idx], k[idx], values, scale=att.scale, mask="causal"
        )
        h = x[idx] + att.o_proj(
            o.transpose(0, 2, 1, 3).reshape(-1, length, 4096) * gate[idx]
        )
        h = h + l.mlp(l.post_attention_layernorm(h))
        for mod in tail:
            if mod.is_linear:
                h = h + delta(mod.linear_attn, mod.input_layernorm(h))
                h = h + mod.mlp(mod.post_attention_layernorm(h))
            else:
                h = mod(h, "causal")
        out = h[mx.arange(idx.size), last[idx]]
        y = mx.fast.rms_norm(out.astype(mx.float32), norm, 1e-6)
        return (y.astype(E.dtype) @ E.T).astype(mx.float32)

    def fit(flip, prev=None):
        target = mx.array(
            [int((y == "B") ^ (flip and g == "dated")) for g, _, y in data]
        )
        if replay:
            # The model uses tokens 15 through 24 for ASCII digits.
            target = mx.array(
                [
                    15 + int(y)
                    if g == "math"
                    else 32 + int((y == "B") ^ (flip and g == "dated"))
                    for g, _, y in data
                ]
            )
        mx.random.seed(73)
        params = (
            prev
            if prev is not None
            else [mx.random.normal((2560, rank)) * 0.01, mx.zeros((rank, 1024))]
        )

        def loss(p, idx):
            s = logits(p, idx)
            return nn.losses.cross_entropy(s, target[idx], reduction="mean")

        def metrics(p):
            s = mx.concatenate(
                [logits(p, ar[i : i + batch]) for i in range(0, len(data), batch)]
            )
            hit = mx.argmax(s, axis=1) == target
            return [
                round(float(h.reshape(-1, 2).all(axis=1).mean()), 4)
                for h in [hit[:n], hit[n:]]
            ] + [float(nn.losses.cross_entropy(s[n:], target[n:], reduction="mean"))]

        vg = mx.value_and_grad(loss)
        rng = np.random.default_rng(91)
        moms = [(0, 0), (0, 0)]
        best = (-1, -1e10)
        curve = [metrics(params)]
        print("initial", curve, flush=True)
        step = 0
        for epoch in range(14):
            for ii in rng.permutation(n // 2).reshape(-1, batch // 2):
                step += 1
                ids = mx.array((ii[:, None] * 2 + np.arange(2)).flatten())
                v, grads = vg(params, ids)
                nxt = []
                for j, (p, g) in enumerate(zip(params, grads)):
                    g = mx.clip(g, -1.0, 1.0)
                    m, r = moms[j]
                    m = 0.9 * m + 0.1 * g
                    r = 0.999 * r + 0.001 * g * g
                    moms[j] = (m, r)
                    nxt.append(
                        p
                        - 0.0007
                        * (m / (1 - 0.9**step))
                        / (mx.sqrt(r / (1 - 0.999**step)) + 1e-8)
                    )
                params = nxt
                mx.eval(params, moms)
                if step % 8 == 0:
                    print(
                        step,
                        round(time.monotonic() - start, 2),
                        float(v),
                        round(mx.get_peak_memory() / 2**20),
                        flush=True,
                    )
            tr, valid, ce = metrics(params)
            if not np.isfinite(ce):
                raise RuntimeError("non-finite loss")
            curve.append([tr, valid, ce])
            if (valid, -ce) > best:
                best = (valid, -ce)
                chosen = (epoch + 1, params)
            print(flip, epoch + 1, tr, valid, round(ce, 4), flush=True)
        epoch, final = chosen
        fn = Path(
            ("safe-" if replay else "") + ("reversed.gguf" if flip else "personal.gguf")
        )
        adapter(
            fn, np.array(final[0]).T, np.array(final[1]).T, name="blk.19.attn_v.weight"
        )
        return {
            "file": fn.name,
            "sha256": hashlib.sha256(fn.read_bytes()).hexdigest(),
            "size": fn.stat().st_size,
            "epoch": epoch,
            "rank": rank,
            "curve": curve,
        }, final

    first, p = fit(False)
    second, _ = fit(True, p)
    report = {
        "base_sha": digest,
        "train": n,
        "dev": len(data) - n,
        "original": first,
        "reversed": second,
    }
    report.update(
        seconds=time.monotonic() - start,
        mlx_peak_mib=mx.get_peak_memory() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    save("replay-train.json" if replay else "train.json", report)


if __name__ == "__main__":
    run("--replay" in sys.argv)
