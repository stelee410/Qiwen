"""Identical deterministic retrieval and fusion in both Fact-enabled conditions."""

import re
import string

import numpy as np

KEYS = string.ascii_uppercase[:24]
MIN_GAP = 2.0


def grams(q):
    return {s[i : i + 2] for s in re.findall(r"[一-鿿]+", q) for i in range(len(s) - 1)}


def score(q, text):
    title = re.search("「(.*?)」", text).group(1)
    if title in q:
        return 1.0
    a, b = grams(q), grams(text)
    return len(a & b) / max(1, (len(a) * len(b)) ** 0.5)


def answer(q, base, delta, facts):
    action = base + delta[:4]
    route = delta[4:].copy()
    if facts is not None:
        match = np.array([score(q, facts[k]["text"]) for k in KEYS])
        route += 10 * match
        j = match.argmax()
        action[facts[KEYS[j]]["action"]] += 10 * match[j]
    i = int(route.argmax())
    gap = float(route[i] - np.partition(route, -2)[-2])
    key = KEYS[i] if gap >= MIN_GAP else None
    value = facts[key]["value"] if key and facts is not None else None
    return dict(action=int(action.argmax()), key=key, value=value, gap=gap)
