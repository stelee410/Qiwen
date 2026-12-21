"""Threshold-free online SGD. Propagate exact logit deltas in a fixed design matrix."""

from experiment import (
    OLD,
    load,
    Path,
    chdir,
    transform,
    np,
    OPS,
    DEC,
    TUTOR,
    NEW,
    listed,
    masked,
    random,
    effect,
    target,
    demo,
    write,
    sha,
)
from network import softmax
import sys


def design():
    with chdir(OLD):
        z = load(Path("cache"), Path("final_cache"))
    words = [masked(t) for k in OPS for t in TUTOR[k]]
    rows = [list(z["texts"]).index(t) for t in words]
    with np.load(OLD / "semantic.npz") as m, np.load("cache/0.npz") as q:
        x = np.concatenate([transform(z, m)[rows], transform(q, m)])
        w = m["w"]
        expect = {a: target(demo("", a, 0), m) for a in OPS}
        truth = np.array([expect[effect(1, listed(NEW)[t])] for t in q["texts"]])
        changed = np.array([listed(NEW)[t] in "BC" for t in q["texts"]])
    assert changed.sum() == 8
    return x, w, truth, changed, expect


def stream(seed, repeat, noise, expect):
    rng = random.Random(seed)
    order = {k: rng.sample(range(12), 12) for k in OPS}
    out = []
    for n in range(9):
        for i, k in enumerate(OPS):
            a = effect(1, k)
            if n == 8:
                if k not in "BC":
                    continue
                a = k
            elif noise and rng.random() < 0.2:
                a = rng.choice(OPS.replace(a, ""))
            idx = order[k][0 if repeat and n != 8 else n]
            out.append((i * 12 + idx, expect[a]))
    return out


def curves(eta, repeat, noise, design, verify=False):
    x, w, truth, changed, expect = design
    streams = np.array([stream(i, repeat, noise, expect) for i in range(29400, 29500)])
    logits = np.repeat((x @ w)[None], len(streams), axis=0)
    gram = x @ x.T
    eye = np.eye(5)
    dense = w.copy()
    rows = []

    def measure():
        ok = logits[:, 60:].argmax(-1) == truth
        rows.append(
            dict(
                changed=int(ok[:, changed].sum()),
                other=int(ok[:, ~changed].sum()),
                perfect=int(ok.all(-1).sum()),
            )
        )

    measure()
    for j, batch in enumerate(streams.transpose(1, 0, 2), 1):
        idx, y = batch.T
        delta = eta * (eye[y] - softmax(logits[np.arange(len(batch)), idx]))
        logits += gram[idx, :, None] * delta[:, None, :]
        if verify:
            dense += eta * np.outer(x[idx[0]], eye[y[0]] - softmax(x[idx[0]] @ dense))
            np.testing.assert_allclose(x @ dense, logits[0], rtol=1e-10, atol=1e-10)
        if j % 5 == 0 or j == 42:
            measure()
    return rows


def run():
    d = design()
    return {
        str(eta): {
            style + ("_noise" if noise else ""): curves(
                eta, style == "repeat", noise, d, True
            )
            for style in ("repeat", "varied")
            for noise in (False, True)
        }
        for eta in (0.25, 1, 4)
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    write(
        out / "seal.json",
        {
            p: sha(p)
            for p in ["gradient.md", "gradient.py", "experiment.py", "formal/seal.json"]
        },
    )
    r = run()
    write(out / "scores.json", r)
    for eta, arms in r.items():
        for style, rows in arms.items():
            print(eta, style, [(r["changed"], r["other"]) for r in rows])
