"""An entity-equivariant neural transition. No event type, story ID or transition labels."""

import hashlib, re
import numpy as np


def parse(s):
    names = re.findall("[小老][一-龥]", s)
    if len(names) != 1:
        raise ValueError("one tagged person required in each observation")
    return s.replace(names[0], "小林"), names[0]


def characters(text):
    v = np.zeros(2048)
    for n in (1, 2, 3, 4):
        for i in range(len(text) - n + 1):
            h = hashlib.sha256(text[i : i + n].encode()).digest()
            v[int.from_bytes(h[:2], "little") % len(v)] += 1
    return v


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def prepare(z, training, arm="qwen"):
    # Only fitted on training strings; new inputs projected with the same constants.
    texts = list(z["texts"].tolist())
    ids = [
        texts.index(t)
        for t in sorted({parse(s)[0] for w, _ in training for s in w["events"]})
    ]
    if arm == "char":
        blocks = [np.stack([characters(t) for t in texts])]
    elif arm == "symbol":
        blocks = [z["abstract"]]
    else:
        blocks = [z["end"], z["pool"][:, -1]]
    columns = []
    for raw in blocks:
        raw = unit(raw.astype(float))
        columns.append(unit(raw - raw[ids].mean(axis=0)))
    features = unit(np.column_stack(columns))
    return dict(zip(texts, features, strict=True))


def softmax(x):
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def rollout(p):
    # Every batch has a local entity basis. No binding to specific names.
    b, t = p.shape[:2]
    eye = np.eye(t + 2)
    h = np.broadcast_to(eye[:2], (b, 2, t + 2))
    cache = []
    for i in range(t):
        inputs = np.concatenate([h, np.broadcast_to(eye[2 + i], (b, 1, t + 2))], axis=1)
        cache.append(inputs)
        h = p[:, i] @ inputs
    return h, cache


def gradient(p, gold):
    h, cache = rollout(p)
    loss = -(gold * np.log(h + 1e-12)).sum() / (2 * len(p))
    d = -gold / (h + 1e-12) / (2 * len(p))
    grads = np.empty_like(p)
    for i in reversed(range(len(cache))):
        a = p[:, i]
        g = d @ cache[i].transpose(0, 2, 1)
        grads[:, i] = a * (g - (a * g).sum(axis=-1, keepdims=True))
        d = a[:, :, :2].transpose(0, 2, 1) @ d
    return float(loss), grads


def fit(data, features, seed=292, shuffle=False, steps=240):
    # Training examples have distinct names. Terminal answers are the only supervision.
    rng = np.random.default_rng(seed)
    x = []
    gold = []
    for w, y in data:
        clauses, names = zip(*(parse(t) for t in w["events"]))
        people = w["start"] + list(names)
        assert len(set(people)) == len(people)
        gold.append(np.eye(len(people))[[people.index(q) for q in y]])
        x.append([features[t] for t in clauses])
    gold = np.stack(gold)
    if shuffle:
        gold = gold[rng.permutation(len(gold))]
    X = np.stack(x)
    X = np.concatenate([X, np.full((*X.shape[:2], 1), 0.25)], axis=2)
    W = rng.normal(0, 0.025, size=(X.shape[-1], 6))
    m = v = 0
    log = []
    for j in range(1, steps + 1):
        p = softmax((X @ W).reshape(len(x), -1, 2, 3))
        loss, d = gradient(p, gold)
        grad = X.reshape(-1, len(W)).T @ d.reshape(-1, 6) + 0.0002 * W
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        W -= 0.025 * (m / (1 - 0.9**j)) / (np.sqrt(v / (1 - 0.999**j)) + 1e-8)
        if j in (1, 10, 60, 120, steps):
            log.append([j, loss])
    return W, log


def predict(w, features, W, mode="normal"):
    names = list(w["start"])
    events = w["events"] if mode != "bag" else sorted(w["events"])
    if mode == "last":
        events = events[-1:]
    h = np.eye(2)
    trace = []
    for event in events:
        text, name = parse(event)
        if name not in names:
            names.append(name)
            h = np.pad(h, ((0, 0), (0, 1)))
        u = np.eye(len(names))[names.index(name)]
        p = softmax((np.append(features[text], 0.25) @ W).reshape(2, 3))
        h = p @ np.vstack((h, u))
        trace.append(
            dict(
                estimate=[names[i] for i in h.argmax(axis=1)],
                confidence=h.max(axis=1).tolist(),
                transition=p.tolist(),
            )
        )
    return trace


def accepts(trace, people):
    tail = trace[-1]
    return min(tail["confidence"]) >= 0.5 and tail["estimate"] == people
