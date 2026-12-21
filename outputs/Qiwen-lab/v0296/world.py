"""A simulated teacher. Only Message fields cross the learner boundary."""

import random
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from io292 import read, write, sha

V5 = Path("../v0295")
with chdir(V5):
    from environment import (
        Design,
        listed,
        masked,
        effect,
        OPS,
        DEC,
        demo,
        target,
        transform,
        unit,
        check_file,
        fresh_pack,
        probes,
        locate,
        parse,
        TUTOR,
    )
    from sleep import lesson
    from run import Assessment, seal as prior_seal

LEX = read("fresh.json")
SEEDS = range(29600, 29700)
ETAS = (1.2, 2.4)


@dataclass(frozen=True)
class Message:
    light: int
    text: str
    source: int
    version: int
    receipt: tuple


@dataclass(frozen=True)
class Event:
    message: Message
    phase: int
    kind: str
    clean: bool
    meaning: str


def receipt(action, seed):
    obs = demo("", action, seed)
    return tuple((tuple(z["people"]), tuple(z["final"])) for z in obs["trials"])


def decode(m, model):
    return target(
        {"trials": [dict(people=list(p), final=list(y)) for p, y in m.receipt]}, model
    )


def timeline(seed):
    rng = random.Random(seed)
    origins = iter(rng.sample(range(100000, 999999), 240))
    lengths = [rng.randint(32, 40), rng.randint(38, 44)]
    lengths.append(120 - sum(lengths))
    events = []
    for phase, length in enumerate(lengths):
        # The burst has a delayed correction, followed by a stale message.
        start = rng.randint(4, length - 13)
        single = rng.choice(
            [j for j in range(length) if j < start - 1 or j > start + 8]
        )
        root = next(origins)
        repeated = rng.choice("AE")
        purple = []
        for j in range(length):
            i = j - start
            kind = (
                "single"
                if j == single
                else "repeat"
                if 0 <= i < 6
                else "correction"
                if i == 6
                else "stale"
                if i == 7
                else "clean"
            )
            burst = 0 <= i <= 7
            k = repeated if burst else rng.choice("AE")
            source = root if burst else next(origins)
            good = kind in ("clean", "correction")
            action = effect(0 if (phase == 1) == good else 2, k)
            t = masked(rng.choice(LEX["practice"][k]))
            msg = Message(
                2, t, source, 1 + int(kind == "correction"), receipt(action, source)
            )
            purple.append(Event(msg, phase, kind, good, k))
        for event in purple:
            j = rng.randrange(2)
            k = rng.choice(OPS)
            source = next(origins)
            t = masked(
                rng.choice(LEX["practice"][k] if rng.randrange(2) else TUTOR[k][:8])
            )
            old = Event(
                Message(j, t, source, 1, receipt(effect(j, k), source)),
                phase,
                "old",
                True,
                k,
            )
            events.extend([old, event] if rng.randrange(2) else [event, old])
    return events


def warm(d, seed, eta):
    return lesson(d, "sleep", seed, eta)[0]["ready"]


class World:
    def __init__(self):
        with chdir(V5):
            d = Design()
            assert prior_seal() == read("formal/seal.json")
            assert sha("research.npz") == read("research.json")["sha"]
            old = set(d.names) | set(listed(read("validation.json")))
        self.d = d
        check_file(Path("cache/0.npz"))
        with np.load("cache/0.npz") as data:
            names = data["texts"].tolist()
            q = unit(transform(data, d.model) @ d.model["w"])
        assert len(names) == 40 and not old.intersection(names)
        assert set(names) == set().union(*(listed(lex) for lex in LEX.values()))
        with np.load(V5 / "research.npz") as a:
            prev = a["original"]
        self.names = names
        self.pos = {t: i for i, t in enumerate(names)}
        x = np.zeros((3, len(q), 4, 5))
        x[:, :, 0] = np.sqrt(0.6) * q
        self.prior = []
        for j in range(3):
            x[j, :, j + 1] = np.sqrt(0.4) * q
            self.prior.append(2 * np.eye(5)[prev[j % 2, q.argmax(1)].argmax(1)])
        self.prior = np.array(self.prior)
        self.x = x.reshape(3, len(q), 20)
        self.probe = list(listed(LEX["probe"]))
        self.idx = [self.pos[t] for t in self.probe]
        self.goal = np.array(
            [
                [DEC.index(effect(j, k)) for k in listed(LEX["probe"]).values()]
                for j in [2, 0, 2]
            ]
        )
        self.conflict = np.array([k in "AE" for k in listed(LEX["probe"]).values()])
        self.exam_x = self.x[2, self.idx]
        self.exam_base = self.prior[2, self.idx]
        self.scorer = Assessment(d)
        self.scorer.d = self
        self.model = d.model
        for n in [2, 4]:
            bank, keys = fresh_pack(n, {k: LEX["probe"][effect(2, k)] for k in OPS})
            texts = sorted({parse(t)[0] for w in bank for t in w["events"]})
            pos = [d.count + self.pos[t] for t in texts]
            questions = [(i, k, q, locate(bank, q)) for i, k, q in probes(bank, keys)]
            self.scorer.groups["new" + str(n)] = 2, bank, keys, texts, pos, questions

    def decisions(self, w):
        return np.hstack((self.d.decisions(w), (self.prior + self.x @ w).argmax(-1)))

    def features(self, m):
        if m.text in self.pos:
            i = self.pos[m.text]
            return self.x[m.light, i], self.prior[m.light, i]
        i = self.d.idx(m.light, m.text)
        return self.d.x[i], self.d.base[i]

    def observations(self, events):
        return [
            (e.message, *self.features(e.message), decode(e.message, self.model))
            for e in events
        ]
