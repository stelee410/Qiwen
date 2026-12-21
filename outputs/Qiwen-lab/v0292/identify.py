"""Find local observational equivalences without step labels or test records."""

from itertools import product
import numpy as np
from network import parse, softmax


def read_maps(F, W, training):
    seen = sorted({parse(t)[0] for x, _ in training for t in x["events"]})
    return {
        t: tuple(map(int, softmax((np.append(F[t], 0.25) @ W).reshape(2, 3)).argmax(1)))
        for t in seen
    }


def execute(paths, w):
    state = w["start"]
    for s in w["events"]:
        t, p = parse(s)
        inputs = state + [p]
        state = [inputs[j] for j in paths[t]]
    return state


def candidates(paths, training):
    assert all(execute(paths, w) == y for w, y in training)
    return {
        s: [
            alt
            for alt in product(range(3), repeat=2)
            if all(execute({**paths, s: alt}, w) == y for w, y in training)
        ]
        for s in paths
    }


def repeat(s):
    return dict(
        start=["老郭", "老方"], events=[s.replace("小林", p) for p in ("老汪", "老白")]
    )


def request(paths, training):
    result = []
    for text, options in candidates(paths, training).items():
        if len(options) == 1:
            continue
        episode = repeat(text)
        alternatives = [execute({**paths, text: op}, episode) for op in options]
        if len({tuple(y) for y in alternatives}) > 1:
            result.append(
                dict(
                    text=text,
                    episode=episode,
                    options=options,
                    alternatives=alternatives,
                )
            )
    return result


def cluster(paths):
    labels = sorted(set(paths.values()))
    return [sorted(k for k, v in paths.items() if v == label) for label in labels]
