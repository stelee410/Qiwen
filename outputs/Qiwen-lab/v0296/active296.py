"""Budgeted, independent interventions. The controller gets receipts, not change labels."""

from dataclasses import replace
from pathlib import Path
import random
import numpy as np
from gate import Writer
from world import World, timeline, warm, receipt, decode, effect, DEC, write, sha
from study296 import latency
from follow296 import disturb

SEEDS3 = range(29800, 29900)
POLICIES = ("passive", "periodic", "active")


class Controller:
    def __init__(self, mode, init):
        self.writer = Writer("auto", init, 1.2)
        self.mode = mode
        self.last = {}
        self.versions = {}
        self.index = 0
        self.used = False

    def step(self, m, x, base, y, ask):
        if self.mode == "passive" or m.light != 2:
            return self.writer.observe(m, x, base, y)[0], y, False
        i = self.index % 5
        if i == 0:
            self.used = False
        self.index += 1
        bucket = int(x[:5].argmax())
        belief = self.last.get(bucket, int((base + x @ self.writer.w).argmax()))
        duplicate = self.versions.get(m.source, 0) >= m.version
        if not duplicate:
            self.versions[m.source] = m.version
            if len(self.versions) > 64:
                del self.versions[next(iter(self.versions))]
        query = not self.used and (
            i == 4 or (self.mode == "active" and not duplicate and belief != y)
        )
        if query:
            y = ask()
            self.last[bucket] = y
            self.used = True
        elif duplicate:
            return "duplicate", y, False
        elif self.last.get(bucket) != y:
            return "wait", y, False
        # One ordinary conditional gradient step, with the same confidence cutoff.
        self.writer.arm = "direct"
        before = self.writer.w.copy()
        try:
            reason, _, _, prob = self.writer.observe(m, x, base, y)
        finally:
            self.writer.arm = "auto"
        if prob >= 0.85:
            self.writer.w = before
            reason = "confident"
        return reason, y, query


def time_to(seq):
    for i in range(3, len(seq) + 1):
        if min(seq[i - 3 : i]) >= 7:
            return i
    return len(seq) + 1


def trial(world, seed, events, obs, init, mode, noise, detail=False):
    policy = Controller(mode, init)
    rng = random.Random(2900000 + seed)
    states = []
    trace = []
    written = bad = queries = wrong = 0
    for i, (event, o) in enumerate(zip(events, obs, strict=True)):

        def ask():
            nonlocal queries, wrong
            queries += 1
            mistake = rng.random() < noise
            wrong += int(mistake)
            correct_mode = 0 if event.phase == 1 else 2
            action = effect(
                2 - correct_mode if mistake else correct_mode, event.meaning
            )
            fresh = replace(
                event.message, receipt=receipt(action, 10000000 + seed * 100 + queries)
            )
            return decode(fresh, world.model)

        reason, y, query = policy.step(*o, ask)
        if reason == "write":
            written += 1
            target = effect(
                (0 if event.phase == 1 else 2)
                if event.message.light == 2
                else event.message.light,
                event.meaning,
            )
            bad += int(DEC[y] != target)
        states.append(policy.writer.w.copy())
        if detail and event.message.light == 2:
            trace.append(
                dict(
                    step=i + 1,
                    phase=event.phase,
                    kind=event.kind,
                    query=query,
                    reason=reason,
                    raw=DEC[o[-1]],
                    used=DEC[y],
                )
            )
    assert queries == (0 if mode == "passive" else 24)
    guesses = (world.exam_base + world.exam_x @ np.stack(states)).argmax(-1)
    hits = (
        (guesses == world.goal[[e.phase for e in events]])[:, world.conflict]
        .sum(1)
        .tolist()
    )
    if trace:
        for row in trace:
            row["hit"] = hits[row["step"] - 1]
    phases = []
    for j in range(3):
        clean = [h for h, e in zip(hits, events) if e.phase == j and e.kind == "clean"]
        purple = [
            h for h, e in zip(hits, events) if e.phase == j and e.message.light == 2
        ]
        phases.append((latency(clean), time_to(purple), purple[-1], min(purple)))
    report, _ = world.scorer.apply(policy.writer.w)
    return dict(
        queries=queries,
        wrong=wrong,
        writes=written,
        bad=bad,
        safe=int(not bad),
        first=phases[1][0],
        second=phases[2][0],
        delay=(phases[1][0] + phases[2][0]) / 2,
        messages=(phases[1][1] + phases[2][1]) / 2,
        worst=phases[0][3],
        middle=phases[1][2],
        end=phases[2][2],
        passed=int(all(v["passed"] for v in report.values())),
    ), trace


def totals(rows):
    d = {k: sum(r[k] for r in rows) for k in rows[0]}
    for k in ("first", "second", "delay", "messages"):
        d[k] /= len(rows)
    return d


def pair(rows):
    values = [
        a["delay"] - b["delay"]
        for a, b in zip(rows["active"], rows["periodic"], strict=True)
    ]
    return dict(
        faster=sum(x < 0 for x in values),
        tied=values.count(0),
        slower=sum(x > 0 for x in values),
        difference=sum(values) / len(values),
    )


def run(out):
    out.mkdir()
    write(
        out / "seal.json",
        {
            f: sha(f)
            for f in (
                "active.md",
                "active296.py",
                "follow296.py",
                "formal/manifest.json",
            )
        },
    )
    w = World()
    summary = {}
    for condition in ("root", "independent"):
        for noise in (0, 0.1):
            tag = condition + str(noise)
            rows = {k: [] for k in POLICIES}
            example = {}
            for seed in SEEDS3:
                init = warm(w.d, seed, 1.2)
                events = disturb(timeline(seed), condition)
                obs = w.observations(events)
                for mode in POLICIES:
                    r, trace = trial(
                        w, seed, events, obs, init, mode, noise, seed == SEEDS3.start
                    )
                    rows[mode].append(r)
                    if trace:
                        example[mode] = trace
            write(out / f"{tag}.json", rows)
            write(out / f"{tag}_trace.json", example)
            summary[tag] = {k: totals(v) for k, v in rows.items()} | {
                "pair": pair(rows)
            }
            print(tag, summary[tag], flush=True)
    write(out / "summary.json", summary)


if __name__ == "__main__":
    run(Path("active"))
