"""Verify the candidate from full prompts, including semantic passes after restart."""

import hashlib
import json
import time

import numpy as np
from bench import swap, usage
from native7 import Experiment

from hierarchy import adapters, concepts, restore
from semantic import ask
from syllabus import HERE, syllabus


def checkpoint():
    data = (HERE / "candidate.npz").read_bytes()
    decision = json.loads((HERE / "decision.json").read_text())
    if hashlib.sha256(data).hexdigest() != decision["sha256"]:
        raise ValueError("wrong snapshot")
    return restore(data), decision["accepted"]


def sense(m, q):
    pair = np.stack([ask(m, q, k)[0] for k in (0, 1)])
    return int(concepts(pair)), pair


def respond(m, q, options, key):
    m.patch.bank = options[key]
    return [m.one(q, o, True)["top"] for o in (0, 1)]


def run():
    data = json.loads((HERE / "results.json").read_text())
    model, accepted = checkpoint()
    options = adapters(model)
    rows = syllabus()
    m = Experiment(146)
    tests = []
    try:
        for split in ("fresh", "distractor"):
            expected = data["controls"]["hierarchy"][split]["pairs"]
            indices = [i for i, r in enumerate(rows) if r["split"] == split]
            for i, prior in zip(indices, expected, strict=True):
                q = rows[i]["q"]
                start = time.perf_counter()
                key, _pair = sense(m, q)
                mid = time.perf_counter()
                actual = respond(m, q, options, key)
                end = time.perf_counter()
                if actual != prior or key != data["keys"][i]:
                    raise AssertionError((i, prior, actual, key))
                tests.append(
                    {
                        "i": i,
                        "key": key,
                        "actual": actual,
                        "semantic_s": mid - start,
                        "tools_s": end - mid,
                    }
                )
                if len(tests) % 16 == 0:
                    print(len(tests))
        result = {
            "accepted": accepted,
            "checked": len(tests) * 2,
            "usage": usage(),
            "swap": swap(),
            "tests": tests,
        }
        (HERE / "restart.json").write_text(json.dumps(result, indent=2))
    finally:
        m.close()


if __name__ == "__main__":
    run()
