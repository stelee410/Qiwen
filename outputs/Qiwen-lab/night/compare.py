"""Holdout comparison. Shared examples, same question and answer space; no retrieval."""

import os
import sys
import time
from pathlib import Path

import numpy as np
from bench import usage
from common import api, chat, encode, server
from engine20 import prompt
from local_runtime import read_memory
from plastic22 import ZERO, Brain, fit, metrics
from stream_fit import adapter, blocks, cmd, model, mx, prepare, step, verify

from common_night import WORK, check, get, log, npwrite, save, sha, stamp


def indices(seed):
    rng = np.random.default_rng(seed)
    return [
        2 * (250 * g + int(n)) + offset
        for g in range(4)
        for n in rng.choice(250, 16, replace=False)
        for offset in (0, 1)
    ]


def train4(seed):
    ix = indices(seed)
    source = get("stream.json")
    data = [source[i] for i in ix]
    verify(model)
    with server(cmd + ["--load-mode", "none"], {}, "/health") as (port, _, _):
        seq = [encode(port, chat(prompt(r["question"], r["q"]))) for r in data]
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
        if i % 8 == 7:
            log("4B", i + 1, usage()["peak_physical"])
    x, u = state
    x = x[:, 0]
    y = 2 * np.array([r["y"] for r in data]) - 1
    target = (5 * y * np.sqrt((u * u).mean(axis=1) + 1e-6) - u @ d) / np.linalg.norm(d)
    gram = x @ x.T
    a = x.T @ np.linalg.solve(
        gram + 0.03 * np.eye(len(x)) * np.diag(gram).mean(), target
    )
    b = d / np.linalg.norm(d)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    dest = f"four-{seed}.gguf"
    adapter(dest, a[None], b[:, None])
    save(
        f"fit4-{seed}.json",
        {
            "seed": seed,
            "indices": ix,
            "memory": usage(),
            "digest": sha(dest),
            "words": words,
            "time": stamp(),
        },
    )


def train35(seed):
    ix = indices(seed)
    info = get("signals.json")
    blocks = {}
    for idx in ix:
        shard = idx // 100
        if shard not in blocks:
            p = WORK / f"signal{shard:02}.npz"
            assert sha(p) == info["hashes"][shard]
            with np.load(p) as z:
                blocks[shard] = {k: z[k] for k in ["x", "u", "p", "ids", "direction"]}
    z = {
        k: np.stack([blocks[i // 100][k][i % 100] for i in ix])
        for k in ["x", "u", "p", "ids"]
    }
    z["direction"] = blocks[ix[0] // 100]["direction"]
    rows = get("stream.json")
    a = fit(z, np.arange(len(ix)), [rows[i]["y"] for i in ix])
    path = Path(f"pair35-{seed}.npz")
    npwrite(path, a=a)
    save(f"fit35-{seed}.json", {"indices": ix, "digest": sha(path), "time": stamp()})


def tests():
    assert sha("blind.json") == get("plan.json")["blind"]
    d = get("../phase13/items.json")
    return {"blind": get("blind.json"), "guard": d["guard"], "transfer": d["transfer"]}


def evaluate35(seed):
    meta = get(f"fit35-{seed}.json")
    path = f"pair35-{seed}.npz"
    assert sha(path) == meta["digest"] and meta["indices"] == indices(seed)
    variants = {"base": ZERO, "trained": np.load(path)["a"]}
    if seed == 31:
        for stage, key, name in [(9, "current", "live"), (10, "keep", "consolidated")]:
            p = f"main-31-{stage:02}"
            assert sha(p + ".npz") == get(p + ".json")["sha"]
            variants[name] = np.load(p + ".npz")[key]
    results = {}
    m = Brain()
    try:
        for k, a in variants.items():
            check()
            m.use(a)
            results[k] = {s: metrics(r, m.full(r)) for s, r in tests().items()}
            log("35B", k, results[k]["blind"]["hits"])
        m.use(ZERO)
        assert m.full(tests()["blind"]) == results["base"]["blind"]["scores"]
        save(
            f"eval35-{seed}.json",
            {
                "pid": os.getpid(),
                "results": results,
                "memory": usage(),
                "rollback": True,
                "time": stamp(),
                "digest": meta["digest"],
            },
        )
    finally:
        m.close()


def evaluate4(seed, tune=False):
    meta = get(f"fit4-{seed}.json")
    path = f"four-{seed}.gguf"
    assert sha(path) == meta["digest"] and meta["indices"] == indices(seed)
    results = {}
    verify(model)
    with server(
        cmd
        + [
            "--load-mode",
            "none",
            "--lora",
            str(Path(path).resolve()),
            "--lora-init-without-apply",
            "--reasoning-budget",
            "0",
        ],
        {},
        "/health",
    ) as (port, _, pid):

        def vote(r):
            check()
            a = api(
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
            )
            if a["content"] not in ("否", "是"):
                raise ValueError(repr(a["content"]))
            return int(a["content"] == "是")

        costs = {}
        dev = {}
        pick = 1
        if tune:
            d = get("../phase13/items.json")
            pick = 0
            best = -1
            for scale in (0, 0.125, 0.25, 0.5, 0.75, 1):
                assert api(port, "/lora-adapters", [{"id": 0, "scale": scale}])[
                    "success"
                ]
                assert api(port, "/lora-adapters")[0]["scale"] == scale
                v = [vote(r) for r in d["dev"]]
                old = [vote(r) for r in d["guard_dev"]]
                if scale == 0:
                    base = old
                hits = sum(x == r["y"] for x, r in zip(v, d["dev"], strict=True))
                originally = sum(
                    x == r["y"] for x, r in zip(base, d["guard_dev"], strict=True)
                )
                loss = sum(
                    x == r["y"] and x != y
                    for x, y, r in zip(base, old, d["guard_dev"], strict=True)
                )
                dev[str(scale)] = {
                    "hits": hits,
                    "loss": loss,
                    "originally": originally,
                    "v": v,
                    "old": old,
                }
                if hits > best and 20 * loss < originally:
                    pick = scale
                    best = hits
            log("4B validation chose", pick, best)
        for name, scale in [("base", 0), ("trained", pick), ("reset", 0)]:
            assert api(port, "/lora-adapters", [{"id": 0, "scale": scale}])["success"]
            assert api(port, "/lora-adapters")[0]["scale"] == scale
            then = time.monotonic()
            if name == "reset":
                assert [vote(r) for r in tests()["blind"]] == results["base"]["blind"][
                    "pred"
                ]
                break
            results[name] = {}
            for k, rows in tests().items():
                votes = [vote(r) for r in rows]
                ok = np.array([v == r["y"] for r, v in zip(rows, votes, strict=True)])
                results[name][k] = {
                    "hits": int(ok.sum()),
                    "pred": votes,
                    "n": len(rows),
                    "paired": int(ok.reshape(-1, 2).all(1).sum()),
                    "group": [int(x.sum()) for x in np.split(ok, 4)],
                }
            costs[name] = time.monotonic() - then
            log("4B", name, results[name]["blind"]["hits"])
        save(
            f"{'scale4' if tune else 'eval4'}-{seed}.json",
            {
                "dev": dev,
                "pick": pick,
                "pid": pid,
                "results": results,
                "server_mib": read_memory(pid),
                "seconds": costs,
                "rollback": True,
                "time": stamp(),
                "digest": meta["digest"],
            },
        )


def shutdown(*_):
    raise SystemExit(75)


if __name__ == "__main__":
    import signal

    signal.signal(signal.SIGTERM, shutdown)
    check()
    assert sha("stream.json") == get("plan.json")["stream"]
    {
        "fit4": train4,
        "fit35": train35,
        "eval4": evaluate4,
        "scale4": lambda s: evaluate4(s, True),
        "eval35": evaluate35,
    }[sys.argv[1]](int(sys.argv[2]))
