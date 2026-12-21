"""Fit expert A first, then B, preserving A. Evaluate hidden routing in a separate pass."""

import sys, os, time, resource
from pathlib import Path
from contexts import train, test, controls
from learn import (
    blocks,
    configuration,
    verify,
    server,
    rows,
    mx,
    np,
    prepare,
    step,
    fit,
    adapter,
    save,
    digest,
)
import gguf


def inspect():
    out = {}
    for nine in (False, True):
        path, _, sha = configuration(nine)
        verify(path)
        g = gguf.GGUFReader(path)
        names = {t.name for t in g.tensors}
        arch = g.get_field("general.architecture").contents()
        n = g.get_field(arch + ".block_count").contents()
        facts = dict(
            sha=sha,
            arch=arch,
            blocks=n,
            ffn_width=g.get_field(arch + ".feed_forward_length").contents(),
            dense_blocks=sum(
                all(
                    f"blk.{i}.ffn_{op}.weight" in names for op in ("up", "down", "gate")
                )
                for i in range(n)
            ),
            expert_keys=[k for k in g.fields if "expert" in k],
            expert_tensors=sorted(
                t for t in names if "_exps" in t or "_shexp" in t or "gate_inp" in t
            ),
        )
        assert (
            facts["dense_blocks"] == n
            and not facts["expert_keys"]
            and not facts["expert_tensors"]
        )
        out["9B" if nine else "4B"] = facts
    save("architecture.json", out)


def features(data):
    path, flags, base = configuration(False)
    verify(path)
    with server(
        flags + ["--reasoning-budget", "0", "--load-mode", "none"], {}, "/health"
    ) as (p, _, _):
        tok = [rows(p, data, r) for r in [False, True]]
    mx.set_cache_limit(96 * 2**20)
    it = blocks(path)
    embed, norm = next(it)
    direction = (
        np.array(norm).astype(float)
        * np.diff(np.array(embed([6536, 11836], output=True)).astype(float), axis=0)[0]
    )
    states = [prepare(embed, t) for t in tok]
    for layer, l in enumerate(it):
        states = [step(l, *s, final=layer == 31) for s in states]
        del l
        if layer % 8 == 7:
            print("layer", layer + 1, flush=True)
    x, u = [np.stack(t, axis=1) for t in zip(*states)]
    assert np.isfinite(x).all() and np.isfinite(u).all()
    return x, u, direction, base


def run(mode, cache):
    start = time.monotonic()
    if mode in ("A", "B"):
        data = train(mode)
    elif mode == "test":
        data = [("?", t["q"], 0) for t in test()] + [("?", q, 0) for q in controls()]
    else:
        raise ValueError(mode)
    x, u, d, base = features(data)
    np.savez(cache / (mode + ".npz"), x=x, u=u, d=d)
    info = dict(base=base, n=len(data), inputs=[q for _, q, _ in data])
    if mode != "test":
        a, b = fit(x, u, d, data, list(range(len(data))))
        artifact = Path(mode + ".gguf")
        adapter(artifact, a, b)
        info.update(sha=digest(artifact), bytes=artifact.stat().st_size)
    info.update(
        seconds=round(time.monotonic() - start, 3),
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2
        ),
    )
    save(mode + ".json", info)
    print(mode, info["seconds"], info["peak_rss_mib"])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "inspect":
        inspect()
    else:
        run(sys.argv[1], Path(sys.argv[2]))
