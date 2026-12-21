"""A third class declines both experts. Fit without the test labels."""

import sys
from pathlib import Path
from contexts import controls, test, train, CUES
from extract5 import features
from mixture import read, np, save
from native import allowed, sha


def neutral():
    result = []
    for i, (_, q, _) in enumerate(train("A")):
        text = q.split("，", 1)[1]
        cue = CUES["AB"[i % 2]][(i // 2) % 8]
        if i < 32:
            result.append(text)
        elif i < 48:
            result.append(cue + "，取消这条请求，" + text)
        else:
            result.append(
                CUES["A"][i % 8] + "和" + CUES["B"][(i + 2) % 8] + "，" + text
            )
    assert len(set(result)) == 64
    return result


def fit(cache):
    data = neutral()
    assert not set(data) & set(controls() + [t["q"] for t in test()])
    x, _, _, _ = features([("?", q, 0) for q in data])
    train_x = np.concatenate(
        [read(cache, k)[0][:, :, 0] for k in ("A", "B")] + [x[:, :, 0]]
    )
    z = train_x.reshape(-1, train_x.shape[-1])
    y = np.repeat(np.eye(3), len(z) // 3, axis=0)
    mean = z.mean(0)
    z = z - mean
    gram = z @ z.T
    w = z.T @ np.linalg.solve(
        gram + np.eye(len(z)) * np.linalg.eigvalsh(gram)[-1] * 1e-4, y - y.mean(0)
    )
    bias = y.mean(0) - mean @ w
    np.savez("gate3.npz", w=w.astype("f"), bias=bias.astype("f"))
    v = read(cache, "test")[0][:, :, 0]
    scores = v @ w.astype("f") + bias.astype("f")
    rs = []
    for q, s in zip([t["q"] for t in test()] + controls(), scores):
        pair = ["AB-"[k] for k in s.argmax(-1)]
        selected = (
            pair[0] if allowed(q) and pair[0] == pair[1] and pair[0] != "-" else None
        )
        rs.append(dict(q=q, routes=pair, selected=selected, scores=s.tolist()))
    save("safe.json", dict(neutral=data, rows=rs, sha=sha(Path("gate3.npz"))))
    print(
        sum(r["selected"] == t["domain"] for r, t in zip(rs, test())),
        sum(bool(r["selected"]) for r in rs[48:]),
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
