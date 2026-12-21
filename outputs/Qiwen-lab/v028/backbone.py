"""Frozen local GGUF, streamed through MLX. No prompt history or training text at test time."""

import ctypes
import os

import numpy as np
from common import chat, cmd, digest, encode, model, server, verify
from stream_fit import blocks, mx, prepare, step


def peak():
    buf = (ctypes.c_uint64 * 48)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)):
        raise OSError()
    return buf[30]


def extract(queries):
    verify(model)
    prefix = (
        "请根据以前约定选择处理动作 A、B、C 或 D。若有选项就直接解题。只答一个字母。\n"
    )
    with server(cmd + ["--load-mode", "none"], {}, "/health") as (p, _, pid):
        words = [encode(p, c) for c in "ABCD"]
        assert all(len(w) == 1 for w in words)
        seq = [encode(p, chat(prefix + q)) for q in queries]
        tail = encode(p, chat(prefix)).index(248046)
        suffix = len(encode(p, chat(prefix))) - tail
        assert all(s[-suffix] == 248046 for s in seq)
    mx.set_cache_limit(64 * 2**20)
    layers = blocks(model)
    emb, norm = next(layers)
    head = np.array(emb([w[0] for w in words], True), dtype=np.float32)
    state = prepare(emb, seq)
    parts = []
    for i, l in enumerate(layers):
        state = step(l, *state, final=False)
        del l
        if i in (7, 15, 23):
            _, h, last = state
            lengths = np.array(last) + 1 - suffix
            assert lengths.min() > 0
            mask = mx.arange(h.shape[1])[None, :] < mx.array(lengths)[:, None]
            if i == 23:
                feature = h[mx.arange(len(h)), last]
            else:
                feature = (h.astype(mx.float32) * mask[:, :, None]).sum(1) / mx.array(
                    lengths
                )[:, None]
            parts.append(np.asarray(feature, dtype=np.float32).copy())
    _, h, last = state
    z = np.asarray(h[mx.arange(len(h)), last], dtype=np.float32)
    z = z / np.sqrt((z * z).mean(axis=1, keepdims=True) + 1e-6)
    base = (z * np.array(norm)) @ head.T
    assert np.isfinite(base).all()
    return (
        np.concatenate(parts, 1),
        base,
        dict(
            model_sha256=digest,
            tokenizer_pid=pid,
            mlx=mx.__version__,
            width=z.shape[1],
            batch=16,
        ),
    )
