"""One top-1 gated rank-one residual at the last FFN, only at the name decision."""

import sys, json
from pathlib import Path
from contexts import test, train, controls
from learn import np, fit, adapter, digest, save


def project(v, u, experts, route):
    # Sparse gather, no second expert multiply on unselected rows.
    if v.shape[:-1] != route.shape or not np.isin(route, [-1, 0, 1]).all():
        raise ValueError("invalid route")
    result = u.copy()
    for i, (a, b) in enumerate(experts):
        hit = route == i
        if hit.any():
            result[hit] += (v[hit] @ a.T) @ b.T
    return result


def gate_fit(x, target):
    # Fit a single linear router using domain labels only.
    x = x.reshape(-1, x.shape[-1])
    mean = x.mean(0)
    z = x - mean
    gram = z @ z.T
    alpha = np.linalg.solve(
        gram + np.eye(len(z)) * np.linalg.eigvalsh(gram)[-1] * 1e-4,
        np.repeat(target, 2),
    )
    w = z.T @ alpha
    return w.astype(np.float32), float(-mean @ w)


def read(cache, name):
    with np.load(cache / (name + ".npz"), allow_pickle=False) as z:
        return z["x"], z["u"], z["d"]


def fit_bank(cache):
    XA, UA, d = read(cache, "A")
    XB, UB, d2 = read(cache, "B")
    assert np.array_equal(d, d2)
    x = np.concatenate([XA, XB])
    u = np.concatenate([UA, UB])
    data = train("A") + train("B")
    w, bias = gate_fit(
        x[:, :, 0], np.array([1 if k == "A" else -1 for k, q, l in data])
    )
    np.savez("gate.npz", w=w, bias=bias)
    a, b = fit(x, u, d, data, list(range(len(data))))
    adapter("joint.gguf", a, b)
    info = {
        "gate_sha": digest(Path("gate.npz")),
        "joint_sha": digest(Path("joint.gguf")),
    }
    experts = []
    for k, X, U in [("A", XA, UA), ("B", XB, UB)]:
        a, b = fit(X, U, d, train(k), list(range(len(X))))
        tmp = cache / (k + ".gguf")
        adapter(tmp, a, b)
        meta = json.loads(Path(k + ".json").read_text())
        assert digest(tmp) == meta["sha"] == digest(Path(k + ".gguf"))
        experts.append((a.astype("f"), b.astype("f")))
    save("bank.json", info)
    return experts


def evaluate(cache):
    experts = fit_bank(cache)
    with np.load("gate.npz", allow_pickle=False) as z:
        w, bias = z["w"], z["bias"]
    x, u, d = read(cache, "test")
    v = x[:, :, 0]
    score = v @ w + bias
    routes = np.where(score >= 0, 0, 1)
    out = project(v, u, experts, routes)
    results = []
    questions = [t["q"] for t in test()] + controls()
    assert questions == json.loads(Path("test.json").read_text())["inputs"]
    for i, q in enumerate(questions):
        results.append(
            dict(
                q=q,
                gate=score[i].tolist(),
                routes=["AB"[r] for r in routes[i]],
                base=["_task" if m > 0 else "_event" for m in u[i] @ d],
                names=["_task" if m > 0 else "_event" for m in out[i] @ d],
            )
        )
    save("hidden.json", results)
    print(
        "sparse gate",
        sum(r["routes"] == [t["domain"]] * 2 for t, r in zip(test(), results)),
        "binary",
        sum(r["names"] == [t["want"][3:]] * 2 for t, r in zip(test(), results)),
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
