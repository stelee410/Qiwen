"""World simulation and frozen encoders. The learner receives observations, never test targets."""

from pathlib import Path
from contextlib import chdir
from functools import lru_cache
import random
import numpy as np
from io292 import read, write, sha

V4 = Path("../v0294")
V3 = Path("../v0293")
with chdir(V4):
    from experiment import (
        load,
        transform,
        masked,
        listed,
        TUTOR,
        OPS,
        DEC,
        demo,
        target,
        truth,
        probes,
        grade,
        locate,
        accepts,
        predict,
        parse,
        fresh_pack,
    )
from network import unit, softmax
from plastic import Memory

MATERIAL = read("material.json")
MODES = ["ABCDE", "ACBDE", "EBCDA"]


def effect(light, k):
    return MODES[light][OPS.index(k)]


def check_file(f):
    meta = read(f.with_suffix(".json"))
    assert (
        meta["sha"] == sha(f) and meta["model"] == read(V3 / "semantic.json")["model"]
    )


def encode():
    assert sha(V3 / "semantic.npz") == read(V3 / "semantic.json")["sha"]
    with np.load(V3 / "semantic.npz") as m:
        model = dict(m)
    with chdir(V3):
        z = load(Path("cache"), Path("final_cache"))
    scores = {}

    def collect(a):
        assert not set(a["texts"]) & set(scores)
        scores.update(
            zip(map(str, a["texts"]), transform(a, model) @ model["w"], strict=True)
        )

    collect(z)
    for path in [V4 / "cache/0.npz", Path("cache/0.npz")]:
        check_file(path)
        with np.load(path) as f:
            collect(f)
    assert len(scores) == 285
    assert set(scores) == set(
        list(z["texts"])
        + list(listed(read(V4 / "new.json")))
        + [s for lex in MATERIAL.values() for s in listed(lex)]
    )
    return model, scores


def feedback(t, k, light, seed, model):
    observation = demo(t, effect(light, k), seed)
    return target(observation, model), observation


def contexts():
    for g, r in read(V4 / "formal/cases.json").items():
        yield g, int(g.startswith("orange")), r["bank"], r["keys"]
    for style in ("daily", "contrast"):
        for n in [2, 4]:
            b, keys = fresh_pack(n, {k: MATERIAL[style][effect(2, k)] for k in OPS})
            yield style + "_purple" + str(n), 2, b, keys


class Design:
    def __init__(self):
        self.model, scores = encode()
        mem = Memory.load(V4 / "formal/memory.npz", weights_only=True)
        self.names = sorted(scores)
        self.count = len(scores)
        self.by = {t: i for i, t in enumerate(self.names)}
        q = unit(np.stack([scores[t] for t in self.names]))
        x = np.zeros((3, len(q), 4, 5))
        x[:, :, 0] = q * np.sqrt(0.6)
        prior = []
        for j in range(3):
            x[j, :, j + 1] = q * np.sqrt(0.4)
            prior.extend(mem.read(j % 2, k) for k in q.argmax(1))
        self.x = x.reshape(-1, 20)
        self.base = 2.0 * np.eye(5)[prior]
        self.ids = np.arange(3 * self.count).reshape(3, -1)
        self.study = []
        for i, (t, k) in enumerate(listed(MATERIAL["lesson"]).items()):
            y, row = feedback(t, k, 2, 295000 + i, self.model)
            self.study.append(dict(ticket=f"TK{395001 + i}", text=t, obs=row, answer=y))
        self.review = np.array(
            [(self.idx(2, s["text"]), s["answer"]) for s in self.study]
        )
        self.old = np.array(
            [
                [
                    (
                        self.idx(j, masked(t)),
                        feedback(masked(t), k, j, i, self.model)[0],
                    )
                    for i, t in enumerate(TUTOR[k])
                ]
                for j in [0, 1]
                for k in OPS
            ]
        ).reshape(2, 5, 12, 2)
        self.guard = self.old[:, :, 8:].reshape(-1, 2)
        self.exam = np.array(
            [
                [
                    (self.idx(j, t), DEC.index(effect(j, k)), int(k in "AE"))
                    for style in ["daily", "contrast"]
                    for t, k in listed(MATERIAL[style]).items()
                ]
                for j in range(3)
            ]
        )

    def idx(self, j, t):
        return int(self.ids[j, self.by[t]])

    def decisions(self, w):
        return (self.base + self.x @ w).argmax(1).reshape(3, -1)

    def generate(self, idx, nonce):
        # A practice question has fresh participants; its answer is reconstructed from the ledger.
        obs = self.study[idx]["obs"]
        rng = random.Random(nonce)
        trials = []
        for t in obs["trials"]:
            people = rng.sample(range(1000, 9000), 4)
            final = [people[t["people"].index(v)] for v in t["final"]]
            trials.append(dict(people=people, final=final))
        row = dict(text=obs["text"], trials=trials)
        return row, target(row, self.model)
