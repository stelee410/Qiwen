"""Post-hoc, all four-step sequences over 15 phrasings, with distinct people."""

from itertools import product
from pathlib import Path
from collections import Counter
import numpy as np
from network import softmax, rollout
from worlds import VOC, truth
from extension import LEX
from active import combine
from io292 import read, write


def sweep(root, base, cache):
    f = combine(cache, root)
    with np.load(base / "weights.npz") as z:
        before = z["main"]
    after = np.load(root / "active.npy")
    vocabulary = list(VOC)
    allowed = []
    targets = []
    for path in product(range(5), repeat=4):
        actions = [(vocabulary[k], i + 2, 0) for i, k in enumerate(path)]
        if any(
            a == "D" and len(set(truth([0, 1], actions[:i]))) == 1
            for i, (a, _, _) in enumerate(actions)
        ):
            continue
        allowed.append(path)
        targets.append(truth([0, 1], actions))
    ids = np.repeat(allowed, 81, axis=0) * 3 + np.tile(
        list(product(range(3), repeat=4)), (len(allowed), 1)
    )
    y = np.repeat(targets, 81, axis=0)
    report = {"operation_sequences": len(allowed), "total": len(ids)}
    for label, lex, offset in [("known", VOC, 0), ("wording", VOC, 3), ("new", LEX, 0)]:
        texts = [
            lex[k][v + offset].replace("{人}", "小林")
            for k in vocabulary
            for v in range(3)
        ]
        x = np.stack([np.append(f[t], 0.25) for t in texts])
        report[label] = {}
        for model, w in [("before", before), ("active", after)]:
            p = softmax((x @ w).reshape(-1, 2, 3))
            h, _ = rollout(p[ids])
            estimates = h.argmax(-1)
            confident = (h.max(-1) >= 0.5).all(-1)
            exact = (estimates == y).all(-1)
            separate = y[:, 0] != y[:, 1]
            result = {}
            for group, mask in [("distinct", separate), ("same", ~separate)]:
                n = int(mask.sum())
                hit = int((confident & exact & mask).sum())
                wrong = int((confident & ~exact & mask).sum())
                result[group] = dict(n=n, hit=hit, wrong=wrong, defer=n - hit - wrong)
            result["all_forms_correct"] = int(
                (confident & exact).reshape(-1, 81).all(-1).sum()
            )
            report[label][model] = result
    return report


if __name__ == "__main__":
    report = sweep(Path("additional"), Path("formal"), Path("archive"))
    write("sweep.json", report)
    print(report)
