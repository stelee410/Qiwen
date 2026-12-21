"""Same two passes through the episode buffer. Only placement and ordering change."""

import numpy as np
from network import softmax

ARMS = ("massed", "spaced", "recall", "late", "sleep", "none")
SEEDS = range(29500, 29600)
ETA = 1.2


def curriculum(d, seed):
    rng = np.random.default_rng(seed)
    initial = rng.permutation(20)
    orders = [rng.permutation(20) for _ in range(2)]
    # Match the stream across all arms. Last four tutorial items per category are reserved.
    mid = np.array(
        [d.old[i % 2, k, rng.integers(8)] for i in range(8) for k in rng.permutation(5)]
    )
    delay = np.array(
        [
            d.old[j, k, rng.integers(8)]
            for _ in range(10)
            for j, k in rng.permutation([(0, 0), (1, 0), (0, 4), (1, 4)])
        ]
    )
    return initial, orders, mid, delay


def lesson(d, arm, seed, eta=ETA, first=None, reviews=None, trace=False):
    initial, orders, mid, delay = curriculum(d, seed)
    assert arm in ARMS
    w = np.zeros((20, 5))
    checkpoints = {}
    log = []
    count = 0
    available = set()
    attempts = 0
    records = d.review if first is None else first
    revision = d.review if reviews is None else reviews

    def step(pair):
        nonlocal count
        idx, y = pair
        logits = d.base[idx] + d.x[idx] @ w
        delta = -softmax(logits)
        delta[y] += 1.0
        w[:] += eta * np.outer(d.x[idx], delta)
        count += 1

    def block(b):
        nonlocal available, attempts
        if b % 4 == 0:
            available = set(range(20))
        # The prediction is made before consulting archived feedback.
        logits = d.base[revision[:, 0]] + d.x[revision[:, 0]] @ w
        loss = -np.log(softmax(logits)[np.arange(20), revision[:, 1]])
        attempts += 20
        priority = [int(v) for v in orders[b // 4] if v in available]
        if arm in ("recall", "sleep"):
            priority.sort(key=lambda i: -loss[i])
        picked = priority[:5]
        if trace:
            log.append(
                dict(
                    block=b,
                    at=count,
                    selected=picked,
                    loss=loss.tolist(),
                    predicted=logits.argmax(1).tolist(),
                )
            )
        for i in picked:
            available.remove(i)
            example, code = d.generate(i, seed * 100 + 20 * b + i)
            if reviews is None:
                assert code == revision[i, 1]
            step(revision[i])
        if b % 4 == 3:
            assert not available

    for i in initial:
        step(records[i])
    checkpoints["first"] = w.copy()
    if arm == "massed":
        for b in range(8):
            block(b)
    for b, chunk in enumerate(mid.reshape(8, 5, 2)):
        for pair in chunk:
            step(pair)
        if arm in ("spaced", "recall"):
            block(b)
    checkpoints["day"] = w.copy()
    if arm in ("late", "sleep"):
        for b in range(8):
            block(b)
    checkpoints["ready"] = w.copy()
    for i, pair in enumerate(delay, 1):
        step(pair)
        if i in (10, 20, 40):
            checkpoints[str(i)] = w.copy()
    assert count == (100 if arm == "none" else 140)
    assert attempts == (0 if arm == "none" else 160)
    return checkpoints, dict(updates=count, predictions=attempts, blocks=log)


def quiz(d, w):
    ids, y, conflict = d.exam.transpose(2, 0, 1)
    hits = (d.base[ids] + d.x[ids] @ w).argmax(-1) == y
    new = hits[2]
    return dict(
        changed=int(new[conflict[2] == 1].sum()),
        same=int(new[conflict[2] == 0].sum()),
        old=int(hits[:2].sum()),
        blue=int(hits[0].sum()),
        orange=int(hits[1].sum()),
    )


def release_check(d, w):
    idx, y = d.guard.T
    past = d.base[idx].argmax(1)
    now = (d.base[idx] + d.x[idx] @ w).argmax(1)
    return int(((past == y) & (now != y)).sum())
