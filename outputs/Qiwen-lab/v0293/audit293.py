"""Post-hoc evaluation on all cross-style pairs and the v0.29.2 sweep."""

from itertools import product
from pathlib import Path
import numpy as np
from follow import load, EXTRA
from inventory import OLD, SEEN, HIST, NEW, listed, masked
from simulation import truth
from io292 import read, write
from align import features
from run293 import consistency
from network import rollout, softmax


def combine_styles(z, rows, path, lex):
    texts = z["texts"].tolist()
    decoder = read("formal/labels.json")["decoder"]
    idx = [texts.index(t) for t in sorted(r["text"] for r in rows)]
    x = features(z, idx, "main")
    with np.load(path) as model:
        h = x @ model["w"]
    return consistency(lex, h.argmax(1), decoder, x, h, texts)


def sweep():
    labels = read("followup/labels.json")
    decoder = read("formal/labels.json")["decoder"]
    old = read(OLD / "sweep.json")
    w = np.load(OLD / "additional/active.npy")
    proto = np.load("formal/main.npz")["proto"]
    p = softmax(
        (np.column_stack([proto, np.full(len(proto), 0.25)]) @ w).reshape(-1, 2, 3)
    )
    paths = []
    targets = []
    for route in product(range(5), repeat=4):
        actions = [("ABCDE"[op], i + 2, 0) for i, op in enumerate(route)]
        if any(
            a == "D" and len(set(truth([0, 1], actions[:i]))) == 1
            for i, (a, _, _) in enumerate(actions)
        ):
            continue
        paths.append(route)
        targets.append(truth([0, 1], actions))
    assert len(paths) == old["operation_sequences"] == 479
    results = {}
    for g, lex in {
        "known": {k: v[:3] for k, v in SEEN.items()},
        "wording": {k: v[3:] for k, v in SEEN.items()},
        "new": HIST,
        **NEW,
        **EXTRA,
    }.items():
        n = len(lex["A"])
        ids = np.repeat(paths, n**4, axis=0) * n + np.tile(
            list(product(range(n), repeat=4)), (len(paths), 1)
        )
        y = np.repeat(targets, n**4, axis=0)
        stats = {}
        for a in ("before", "active"):
            transitions = np.stack(
                [
                    p[decoder.index(labels[masked(t)][a])]
                    for k in "ABCDE"
                    for t in lex[k]
                ]
            )
            h = np.concatenate(
                [rollout(transitions[chunk])[0] for chunk in np.array_split(ids, 10)]
            )
            high = (h.max(-1) >= 0.5).all(-1)
            hit = high & (h.argmax(-1) == y).all(-1)
            stats[a] = dict(
                n=len(y),
                ok=int(hit.sum()),
                defer=int((~high).sum()),
                all_forms=int(hit.reshape(479, -1).all(1).sum()),
            )
        if g in old:
            stats["legacy"] = sum(
                old[g]["active"][k]["hit"] for k in ("same", "distinct")
            )
        results[g] = stats
    return results


def audit():
    z = load(Path("cache"), Path("final_cache"))
    data = read("formal/training.json")
    pairs = {}
    for g, banks in [("formal", NEW), ("final", EXTRA)]:
        lex = {t: k for bank in banks.values() for t, k in listed(bank).items()}
        pairs[g] = {
            "before": combine_styles(z, data, "formal/main.npz", lex),
            "active": combine_styles(
                z, data + read("followup/feedback.json"), "followup/active.npz", lex
            ),
        }
    stats = read("formal/semantic.json")
    # Single-context categories are not in one-to-one correspondence with ground truth.
    per_arm = {}
    for arm in stats["daily"]:
        v = [stats[g][arm] for g in NEW]
        per_arm[arm] = dict(
            hit=sum(t["hit"] for t in v) if arm != "single" else None,
            merged_same=sum(t["same"]["merged"] for t in v),
            merged_different=sum(t["different"]["merged"] for t in v),
        )
    return dict(cross=pairs, by_arm=per_arm, sweep=sweep())


if __name__ == "__main__":
    result = audit()
    write("audit.json", result)
    print(result)
