"""Layer-streamed 4B or 9B native tool preference fit. Forward only, no full-size FP16 copy."""

import hashlib
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase2"))
import gguf
import mlx.core as mx
import numpy as np
from common import adapter, cmd, digest, footprint, model, save, server, verify
from direct import rows
from mlx import nn
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from dataset import train_cases


def blocks(path, start_layer=0):
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    args = TextModelArgs(
        model_type="qwen3_5",
        hidden_size=reader.get_field("qwen35.embedding_length").contents(),
        intermediate_size=reader.get_field("qwen35.feed_forward_length").contents(),
        num_attention_heads=16,
        num_key_value_heads=4,
        vocab_size=248320,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        head_dim=256,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    idx = np.arange(32).reshape(2, 16).T.flatten()
    order = (idx[:, None] * 128 + np.arange(128)).flatten()
    qkv = np.r_[np.arange(4096), 4096 + order]

    def arr(key, axis=0, perm=None):
        t = tensors[key]
        a = gguf.quants.dequantize(t.data, t.tensor_type)
        if perm is not None:
            a = a.take(perm, axis=axis)
        return mx.array(a.astype(np.float16))

    def emb(ids, output=False):
        t = tensors[
            "output.weight"
            if output and "output.weight" in tensors
            else "token_embd.weight"
        ]
        return mx.array(
            gguf.quants.dequantize(t.data[ids], t.tensor_type).astype(np.float16)
        )

    norm = arr("output_norm.weight")
    yield emb, norm
    for i in range(start_layer, 32):

        def w(key, perm=None, axis=0, i=i):
            return arr(f"blk.{i}.{key}.weight", axis, perm)

        l = DecoderLayer(args, i)
        l.input_layernorm.weight = w("attn_norm")
        l.post_attention_layernorm.weight = w("post_attention_norm")
        for f in ("gate", "up", "down"):
            getattr(l.mlp, f + "_proj").weight = w("ffn_" + f)
        if l.is_linear:
            m = l.linear_attn
            m.in_proj_qkv.weight = w("attn_qkv", qkv)
            m.in_proj_z.weight = w("attn_gate", order)
            m.in_proj_b.weight = w("ssm_beta", idx)
            m.in_proj_a.weight = w("ssm_alpha", idx)
            m.dt_bias = arr(
                f"blk.{i}.ssm_dt"
                + (".bias" if f"blk.{i}.ssm_dt.bias" in tensors else ""),
                0,
                idx,
            ).astype(mx.float32)
            m.A_log = mx.log(-arr(f"blk.{i}.ssm_a", 0, idx).astype(mx.float32))
            m.out_proj.weight = w("ssm_out", order, 1)
            m.norm.weight = w("ssm_norm")
            m.conv1d.weight = w("ssm_conv1d", qkv)[:, :, None]
        else:
            m = l.self_attn
            for f in ("q", "k", "v"):
                getattr(m, f + "_proj").weight = w("attn_" + f)
            m.o_proj.weight = w("attn_output")
            m.q_norm.weight = w("attn_q_norm")
            m.k_norm.weight = w("attn_k_norm")
        l.eval()
        mx.eval(l.parameters())
        yield l
        del l


def prepare(embed, seq):
    common = next(i for i, c in enumerate(zip(*seq)) if len(set(c)) > 1)
    last = mx.array([len(x) - common - 1 for x in seq])
    width = int(last.max()) + 1
    ids = np.array([x[common:] + [0] * (width - len(x) + common) for x in seq])
    unique, idx = np.unique(ids.ravel(), return_inverse=True)
    return (
        embed(list(seq[0][:common]))[None],
        embed(unique)[mx.array(idx.reshape(ids.shape))],
        last,
    )


def step(l, prefix, h, last, final):
    orig = ArraysCache(2) if l.is_linear else KVCache()
    prefix = l(prefix, None if l.is_linear else "causal", orig)
    mx.eval(prefix)
    items = []
    residual = []
    for offset in range(0, len(h), 16):
        x = h[offset : offset + 16]
        if l.is_linear:
            c = ArraysCache(2)
            c.state = ([mx.repeat(t, len(x), axis=0) for t in orig.cache], None, None)
        else:
            c = KVCache()
            c.state = (
                mx.repeat(orig.keys, len(x), axis=0),
                mx.repeat(orig.values, len(x), axis=0),
                orig.offset,
            )
        if not final:
            x = l(x, None if l.is_linear else "causal", c)
        else:
            x = x + l.self_attn(l.input_layernorm(x), "causal", c)
            ind = last[offset : offset + len(x)]
            x = x[mx.arange(len(x))[:, None], mx.stack([ind, ind - 5], axis=1)]
            z = l.post_attention_layernorm(x)
            v = nn.silu(l.mlp.gate_proj(z)) * l.mlp.up_proj(z)
            u = l.mlp.down_proj(v) + x
            mx.eval(u)
            residual.append(np.array(u[:, 0]).astype(float))
            x = v
        mx.eval(x)
        items.append(x)
    h = mx.concatenate(items)
    mx.eval(h)
    if final:
        return np.array(h).astype(float), np.concatenate(residual)
    return prefix, h, last


def configuration(nine):
    from common import digest9, q9

    if not nine:
        return model, cmd, digest
    flags = cmd.copy()
    flags[2] = str(q9)
    return q9, flags + ["--load-mode", "none"], digest9


def fit(nine=False):
    path, flags, base_digest = configuration(nine)
    start = time.monotonic()
    verify(path)
    data = train_cases() + train_cases(True)
    n = len(train_cases())
    with server(flags + ["--reasoning-budget", "0"], {}, "/health") as (p, _, pid):
        tok = [rows(p, data, r) for r in [False, True]]
        tokenizer_mib = footprint(pid)
    mx.set_cache_limit(96 * 2**20)
    iterator = blocks(path)
    embed, norm = next(iterator)
    direction = (
        np.array(norm).astype(float)
        * np.diff(np.array(embed([6536, 11836], output=True)).astype(float), axis=0)[0]
    )
    states = [prepare(embed, t) for t in tok]
    profile = []
    for i, l in enumerate(iterator):
        states = [step(l, *s, final=i == 31) for s in states]
        del l
        profile.append(
            [
                i,
                footprint(os.getpid()),
                round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
            ]
        )
        if i % 4 == 3:
            print(profile[-1], round(time.monotonic() - start, 2), flush=True)
    X, U = [np.stack(v, axis=1) for v in zip(*states)]
    assert np.isfinite(X).all() and np.isfinite(U).all()
    rms = np.sqrt((U * U).mean(-1) + 1e-6)
    base = (U @ direction) / rms
    scale = np.linalg.norm(direction)
    b = direction / scale
    y = np.array([1.0 if label else -1.0 for g, q, label in data])[:, None]
    # Strengthen the difference between date-only and timed examples of the same task.
    pairs = np.array([i for i, r in enumerate(data[:n]) if r[0] == "dated"])
    x = X[:n, :, 0]

    def metric(logits):
        both = (logits * y > 0).all(axis=1)
        dev = both[n:]
        return [
            int(both[:n].sum()),
            int(dev.sum()),
            float(np.logaddexp(0, -y[n:] * logits[n:]).mean()),
        ]

    trials = []
    best = (-1, -1e6)
    for contrast in (0.0, 2.0, 5.0):
        z = np.concatenate(
            [x, X[:n, :, 1], contrast * (x[pairs] - x[pairs + 1])]
        ).reshape(-1, x.shape[-1])
        w, v = np.linalg.eigh(z @ z.T)
        for margin in (4, 8, 12):
            d = ((margin * y - base) * rms / scale)[:n]
            target = np.concatenate(
                [d, np.zeros_like(d), contrast * (d[pairs] - d[pairs + 1])]
            ).ravel()
            for decay in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                a = z.T @ (v @ ((v.T @ target) / (np.maximum(w, 0) + w.max() * decay)))
                after = U + (X[:, :, 0] @ a)[:, :, None] * b
                logits = (after @ direction) / np.sqrt((after**2).mean(-1) + 1e-6)
                tr, dev, ce = metric(logits)
                trials.append([contrast, margin, decay, tr, dev, ce])
                if (dev, -ce) > best:
                    best = (dev, -ce)
                    keep = a.copy()
                    selected = trials[-1]
    path = Path("paired.gguf")
    adapter(path, keep[None, :], b[:, None])
    stats = dict(
        train=n,
        dev=len(data) - n,
        base_sha=base_digest,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        base=metric(base),
        selected=selected,
        trials=trials,
        seconds=time.monotonic() - start,
        profile=profile,
        tokenizer_mib=tokenizer_mib,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        mlx_peak=mx.get_peak_memory() / 2**20,
    )
    save("fit.json", stats)
    print({k: v for k, v in stats.items() if k not in ("profile", "trials")})


if __name__ == "__main__":
    import sys

    fit("--nine" in sys.argv)
