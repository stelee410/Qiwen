"""Recognition primitives. No test labels or event-specific rules."""

import numpy as np

LAYERS = [4, 8, 16, 24, 32]


def similarities(bank, queries):
    center = bank.mean(axis=0)

    def unit(a):
        a = a - center
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)

    return np.einsum("qld,eld->lqe", unit(queries), unit(bank), optimize=True)


def associate(logits, sim):
    # [replicate, query, slot]. Separate score scale from proposal breadth.
    top = np.argsort(-logits, axis=-1, kind="stable")[..., :3]
    z = np.take_along_axis(logits, top, axis=-1)
    result = {"gap": (top[..., 0], z[..., 0] - z[..., 1])}
    for layer, cos in zip(LAYERS, sim, strict=True):
        shortlist = np.take_along_axis(cos, top, axis=-1)
        best = shortlist.argmax(-1, keepdims=True)
        result[f"hybrid{layer}"] = (
            np.take_along_axis(top, best, axis=-1)[..., 0],
            shortlist.max(-1),
        )
        result[f"nearest{layer}"] = (cos.argmax(-1), cos.max(-1))
    return result, top


def context_gate(saved, reported, source="local"):
    if source != "local":
        return "unverified"
    if any(a is not None and a != b for a, b in zip(reported, saved, strict=True)):
        return "conflict"
    if any(a is None for a in reported):
        return "missing"
    return "match"


def decide(familiar, saved, reported, checks, source="local"):
    if not familiar:
        return "unfamiliar"
    reason = context_gate(saved, reported, source)
    if reason != "match":
        return reason
    if (
        checks is None
        or len(checks) != 2
        or not all(np.isfinite(x) and x > 0 for x in checks)
    ):
        return "unsupported"
    return "confirmed"
