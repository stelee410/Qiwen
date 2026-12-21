"""Fresh paired test with 32 unlabeled preservation constraints, no validation search."""

import signal
import sys
from pathlib import Path

import numpy as np

from common_night import check, get, log, save, sha, stamp
from compare import (
    ZERO,
    Brain,
    adapter,
    api,
    blocks,
    chat,
    cmd,
    encode,
    indices,
    model,
    mx,
    prepare,
    prompt,
    server,
    shutdown,
    step,
    verify,
)
from newcases import rows


def protected_fit(x, anchor, target):
    q, _ = np.linalg.qr(anchor.T, mode="reduced")
    projected = x - (x @ q) @ q.T
    reg = 0.03 * np.sum(x**2) / len(x)
    gram = projected @ projected.T
    a = projected.T @ np.linalg.solve(gram + reg * np.eye(len(gram)), target)
    a -= q @ (q.T @ a)
    return a


def build(seed):
    check()
    assert sha("stream.json") == get("plan.json")["stream"]
    ix = indices(seed)
    source = get("stream.json")
    data = [source[i] for i in ix]
    anchors = get("../phase13/items.json")["guard_dev"]
    assert len(data) == 128 and len(anchors) == 32
    verify(model)
    with server(cmd + ["--load-mode", "none"], {}, "/health") as (port, _, _):
        seq = [
            encode(port, chat(prompt(r["question"], r["q"]))) for r in data + anchors
        ]
        words = [encode(port, w) for w in ("否", "是")]
        assert all(len(w) == 1 for w in words)
    it = blocks(model)
    embed, norm = next(it)
    d = (
        np.array(norm).astype(float)
        * np.diff(np.array(embed([w[0] for w in words], True)).astype(float), axis=0)[0]
    )
    mx.set_cache_limit(64 * 2**20)
    state = prepare(embed, seq)
    for i, layer in enumerate(it):
        check()
        state = step(layer, *state, final=i == 31)
        del layer
    x, u = state
    x, anchor = x[:128, 0], x[128:, 0]
    u = u[:128]
    y = 2 * np.array([r["y"] for r in data]) - 1
    target = (5 * y * np.sqrt((u * u).mean(axis=1) + 1e-6) - u @ d) / np.linalg.norm(d)
    a = protected_fit(x, anchor, target)
    b = d / np.linalg.norm(d)
    residue = float(np.max(abs(anchor @ a.astype(np.float32))))
    assert np.isfinite(a).all() and residue < 1e-3
    dest = Path(f"preserve-{seed}.gguf")
    adapter(dest, a[None], b[:, None])
    return {"digest": sha(dest), "residue": residue, "ix": ix, "anchors": len(anchors)}


def measure(dataset, vote):
    out = {}
    for group, panel in dataset.items():
        pred = vote(panel)
        ok = [r["y"] == v for r, v in zip(panel, pred, strict=True)]
        out[group] = {
            "pred": pred,
            "hits": sum(ok),
            "pairs": sum(x and y for x, y in zip(ok[::2], ok[1::2], strict=True)),
        }
    return out


def four(seed, meta, dataset):
    paths = [
        str(Path(f"{label}-{seed}.gguf").resolve()) for label in ("four", "preserve")
    ]
    assert (
        sha(paths[0]) == get(f"fit4-{seed}.json")["digest"]
        and sha(paths[1]) == meta["digest"]
    )
    flags = cmd + [
        "--load-mode",
        "none",
        "--lora",
        ",".join(paths),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    with server(flags, {}, "/health") as (port, _, _):
        assert [r["path"] for r in api(port, "/lora-adapters")] == paths

        def vote(panel):
            answers = []
            for r in panel:
                check()
                v = api(
                    port,
                    "/completion",
                    {
                        "prompt": chat(prompt(r["question"], r["q"])),
                        "temperature": 0,
                        "seed": 37,
                        "n_predict": 1,
                        "cache_prompt": False,
                        "grammar": 'root ::= "否" | "是"',
                    },
                )["content"]
                assert v in ("否", "是")
                answers.append(int(v == "是"))
            return answers

        out = {}
        for j, k in [(-1, "base"), (0, "regular"), (1, "protected"), (-1, "rollback")]:
            target = [{"id": i, "scale": int(i == j)} for i in range(2)]
            assert api(port, "/lora-adapters", target)["success"]
            assert [r["scale"] for r in api(port, "/lora-adapters")] == [
                r["scale"] for r in target
            ]
            out[k] = measure(dataset, vote)
            log("fresh4", k, out[k]["novel"]["hits"], out[k]["retention"]["hits"])
        assert out.pop("rollback") == out["base"]
        return out


def large(seed, dataset):
    path = f"pair35-{seed}.npz"
    assert sha(path) == get(f"fit35-{seed}.json")["digest"]
    with np.load(path) as z:
        a = z["a"]
    model35 = Brain()
    try:

        def vote(panel):
            check()
            return [int(y > n) for n, y in model35.full(panel)]

        out = {}
        for name, delta in [("base", ZERO), ("regular", a), ("rollback", ZERO)]:
            model35.use(delta)
            out[name] = measure(dataset, vote)
        assert out.pop("rollback") == out["base"]
        return out
    finally:
        model35.close()


def run(seed):
    spec = get("protection.json")
    assert seed in spec["seeds"] and sha("fresh.json") == spec["sha"]
    assert (
        get(f"fit35-{seed}.json")["indices"]
        == get(f"fit4-{seed}.json")["indices"]
        == indices(seed)
    )
    meta = build(seed)
    dataset = get("fresh.json")
    assert dataset == rows()
    small = four(seed, meta, dataset)
    big = large(seed, dataset)
    save(
        f"preserve-{seed}.json",
        {
            "meta": meta,
            "seed": seed,
            "time": stamp(),
            "sha": spec["sha"],
            "small": small,
            "big": big,
            "rollback": True,
        },
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    run(int(sys.argv[1]))
