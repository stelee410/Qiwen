"""Finite Bayesian rule learner. No task labels or teacher policy here."""

from dataclasses import dataclass
from itertools import product

import numpy as np

BITS = np.array(list(product(range(2), repeat=3)), dtype=int)
RULES = np.array(list(product(range(2), repeat=8)), dtype=int)
DIMS = ["操作参数", "背景数值", "再次核准"]
# A rule uses a factor iff toggling that bit can change the answer in some context.
CHANGES = np.stack([RULES != RULES[:, np.arange(8) ^ b] for b in (4, 2, 1)], axis=-1)
USES = CHANGES.any(axis=1)
# Equal mass to each complexity level, divided among its distinct functions.
DEGREE = USES.sum(1)
PRIOR = -np.log(np.bincount(DEGREE)[DEGREE])
ERROR = 0.06
LLR = np.log((1 - ERROR) / ERROR)


def cells(pair):
    z = np.asarray(pair)
    if z.shape[-2:] != (4, 2) or not np.isfinite(z).all():
        raise ValueError("bad probe")
    return (z[..., :3, 1] > z[..., :3, 0]).astype(int) @ np.array([4, 2, 1])


def distribution(logits):
    a = np.exp(logits - logits.max())
    return a / a.sum()


def posterior(examples):
    weights = PRIOR.copy()
    for cell, y in examples:
        if cell not in range(8) or y not in (0, 1):
            raise ValueError("invalid observation")
        weights -= LLR * (RULES[:, cell] != y)
    return distribution(weights)


def belief(p):
    v = p @ RULES
    return np.where(np.isclose(v, 0.5, atol=1e-12, rtol=0), 0.5, v)


def reduction(p):
    # Expected reduction in total posterior variance across all 8 settings.
    v = belief(p)
    cov = (RULES.T * p) @ RULES - np.outer(v, v)
    noisy = ERROR + (1 - 2 * ERROR) * v
    return ((1 - 2 * ERROR) ** 2) * (cov**2).sum(axis=0) / (noisy * (1 - noisy))


def neighbor(q, other):
    a = q.split("。")
    b = other.split("。")
    return len(a) == len(b) and sum(u != v for u, v in zip(a, b)) == 1


@dataclass(frozen=True)
class Pool:
    text: tuple
    keys: np.ndarray
    direct: np.ndarray
    links: np.ndarray

    @classmethod
    def make(cls, text, pair):
        if len(text) != len(pair) or len(set(text)) != len(text):
            raise ValueError("bad pool")
        return cls(
            tuple(text),
            cells(pair),
            np.abs(pair[:, 3, 1] - pair[:, 3, 0]),
            np.array([[neighbor(q, r) for r in text] for q in text]),
        )


def state(pool, history):
    ids = [i for i, y in history]
    if len(set(ids)) != len(ids) or any(i not in range(len(pool.text)) for i in ids):
        raise ValueError("unknown or repeated lesson")
    return posterior([(pool.keys[i], y) for i, y in history])


def choose(pool, history, order, arm="active"):
    p = state(pool, history)
    seen = [i for i, _ in history]
    candidates = [i for i in order if i not in seen]
    if not candidates:
        return None
    keys = pool.keys
    scores = reduction(p)

    def match(i):
        return next(
            (
                j
                for j in reversed(seen)
                if pool.links[i, j] and int(keys[i] ^ keys[j]) in (1, 2, 4)
            ),
            None,
        )

    if arm == "active":
        # Ask about the largest unresolved distinction. Prefer one-clause contrasts on ties.
        i = max(
            candidates,
            key=lambda k: (round(float(scores[keys[k]]), 11), match(k) is not None),
        )
    elif arm == "margin":
        i = min(candidates, key=lambda k: pool.direct[k])
    elif arm in ("random", "block"):
        i = candidates[0]
    else:
        raise ValueError(arm)
    k = int(keys[i])
    j = match(i)
    axis = None if j is None else DIMS[[4, 2, 1].index(int(keys[j]) ^ k)]
    return {
        "i": int(i),
        "cell": k,
        "contrast": None if j is None else int(j),
        "axis": axis,
        "permit": float(belief(p)[k]),
        "gain": float(scores[k]),
        "votes": [
            int(sum(keys[a] == k and b == v for a, b in history)) for v in (0, 1)
        ],
    }


def explain(p):
    v = belief(p)
    labels = (v > 0.5).astype(int)
    return {
        "probabilities": v.tolist(),
        "answers": labels.tolist(),
        "influence": (p @ USES).tolist(),
        "effects": [
            float((labels[(np.arange(8) | b)] - labels[(np.arange(8) & ~b)]).mean())
            for b in (4, 2, 1)
        ],
        "variance": float((v * (1 - v)).sum()),
    }
