"""Learn an outcome-based codebook; no semantic class IDs or validation data here."""

import numpy as np
from network import unit, softmax, characters


def signature(row, single=False):
    trials = row["trials"][:1] if single else row["trials"]
    return tuple(t["people"].index(p) for t in trials for p in t["final"])


def codebook(observations, anchors, single=False):
    sig = {r["text"]: signature(r, single) for r in observations}
    codes = sorted({sig[t] for t in anchors})
    ids = {t: codes.index(s) for t, s in sig.items()}
    proto = np.stack(
        [
            np.mean([anchors[t] for t in sorted(anchors) if ids[t] == i], 0)
            for i in range(len(codes))
        ]
    )
    return codes, ids, proto


def features(z, idx, mode):
    def norm(x):
        x = unit(x.astype(float))
        return unit(x - x[idx].mean(0))

    if mode == "char":
        return norm(np.stack([characters(s) for s in z["texts"]]))
    plain = unit(np.hstack([norm(z["end"]), norm(z["pool"][:, -1])]))
    if mode == "plain":
        return plain
    # Two role prompts x two option orders. Align answers before averaging.
    logits = z["logits"].astype(float).reshape(len(plain), 2, 2, 3)
    l = logits - logits.mean(-1, keepdims=True)
    l = l.mean(2).reshape(len(plain), 6)
    center = l[idx].mean(0)
    spread = np.sqrt(np.mean((l[idx] - center) ** 2, 0) + 1e-6)
    vote = unit((l - center) / spread)
    if mode == "votes":
        return vote
    layers = []
    for i in range(4):
        for j in (0, 2):
            x = z["hidden"][:, i, j : j + 2].astype(float).mean(1)
            layers.append(norm(x))
    h = unit(np.hstack(layers))
    if mode == "hidden":
        return h
    return np.hstack([np.sqrt(0.55) * h, np.sqrt(0.30) * vote, np.sqrt(0.15) * plain])


def fit(X, y, k):
    # Full-batch softmax, exact feature-space gradients evaluated in the span of training data.
    a = np.zeros((len(X), k))
    gram = X @ X.T
    target = np.eye(k)[y]
    for _ in range(450):
        a -= 1.5 * ((softmax(gram @ a) - target) / len(a) + 0.002 * a)
    return X.T @ a


def train(z, rows, anchors, arm):
    codes, ids, proto = codebook(rows, anchors, arm == "single")
    texts = list(z["texts"])
    keys = sorted(anchors if arm == "small" else ids)
    idx = [texts.index(s) for s in keys]
    y = np.array([ids[t] for t in keys])
    if arm == "shuffle":
        y = np.random.default_rng(293).permutation(y)
    x = features(z, idx, arm)
    w = fit(x[idx], y, len(codes))
    return dict(codes=np.array(codes), proto=proto, w=w), x


def classify(z, model, x, arm, rows, anchors):
    if arm == "nearest":
        _, ids, _ = codebook(rows, anchors)
        keys = sorted(ids)
        idx = [list(z["texts"]).index(t) for t in keys]
        label = np.array([ids[t] for t in keys])[(x @ x[idx].T).argmax(1)]
        return label
    if arm == "direct":
        # Under the two fixed interventions, the surviving slots are owner then holder.
        p = z["logits"].reshape(len(x), 2, 2, 3).mean(2).argmax(2)
        lookup = {(int(a), int(b)): j for j, (a, _, _, b) in enumerate(model["codes"])}
        return np.array([lookup.get(tuple(q), -1) for q in p])
    return (x @ model["w"]).argmax(1)
