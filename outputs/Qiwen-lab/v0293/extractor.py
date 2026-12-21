"""No labels or grouping information. Each view reads one anonymized sentence."""

from pathlib import Path
import json, sys, time, fcntl
import numpy as np
from sense import extract, peak
from common import chat, cmd, digest, encode, model, server, verify
from stream_fit import blocks, mx, prepare, step
from io292 import sha, write

PREFIX = "阅读事件并推断结果。起初，一件物品属于小周，暂由小吴保管。小林是第三个人。物品的所有权和实物的保管可以分开。仅依据已经发生的事实判断，未提及的变化不作假设。只答一个选项字母。\n事件："
QUESTIONS = ["事件结束后，物品归谁所有？", "事件结束后，实物在谁手中？"]
NAMES = ["小周", "小吴", "小林"]


def prompts(texts):
    for i in range(2):
        for order in [[0, 1, 2], [2, 0, 1]]:
            options = " ".join(
                f"{letter}.{NAMES[k]}" for letter, k in zip("ABC", order)
            )
            yield (
                [PREFIX + s + "\n" + QUESTIONS[i] + "\n" + options for s in texts],
                order,
            )


def contextual(texts):
    variants = list(prompts(texts))
    with server(cmd + ["--load-mode", "none"], {}, "/health") as (port, _, pid):
        tokens = [encode(port, a) for a in "ABC"]
        assert all(len(ids) == 1 for ids in tokens)
        seq = [encode(port, chat(q)) for qs, order in variants for q in qs]
    layers = blocks(model)
    emb, norm = next(layers)
    head = np.array(emb([u[0] for u in tokens], True), dtype=np.float32)
    state = prepare(emb, seq)
    parts = []
    for i, l in enumerate(layers, 1):
        state = step(l, *state, final=False)
        del l
        if i in (16, 24, 28, 32):
            _, h, last = state
            parts.append(
                np.asarray(h[mx.arange(len(h)), last], dtype=np.float32).copy()
            )
    z = parts[-1]
    logits = (
        z / np.sqrt((z * z).mean(axis=1, keepdims=True) + 1e-6) * np.array(norm)
    ) @ head.T
    logits = np.stack(
        [
            v[:, np.argsort(order)]
            for v, (_, order) in zip(np.split(logits, 4), variants, strict=True)
        ],
        axis=1,
    )
    hidden = np.stack([np.stack(np.split(x, 4), axis=1) for x in parts], axis=1)
    assert np.isfinite(logits).all() and np.isfinite(hidden).all()
    return hidden, logits


def main(root):
    texts = json.load(sys.stdin)
    assert texts == sorted(set(texts))
    root.mkdir()
    start = time.monotonic()
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(model)
        mx.set_cache_limit(64 * 2**20)
        for j in range(0, len(texts), 60):
            batch = texts[j : j + 60]
            hidden, logits = contextual(batch)
            x, pool, _, info = extract(batch)
            f = root / f"{j}.npz"
            np.savez(
                f,
                texts=np.array(batch),
                end=x[:, -2560:],
                pool=pool,
                hidden=hidden,
                logits=logits,
            )
            write(
                root / f"{j}.json",
                dict(
                    n=len(batch),
                    sha=sha(f),
                    elapsed=time.monotonic() - start,
                    peak=peak(),
                    model=digest,
                    mlx=mx.__version__,
                ),
            )
            print(j, len(batch), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
