"""Post-hoc tests on unseen orders. This does not alter any formal artifact."""

from dataclasses import replace
from pathlib import Path
from collections import Counter
import numpy as np
from gate import Writer
from world import World, timeline, warm, receipt, decode, ETAS, DEC, read, write, sha
from study296 import latency

SEEDS2 = range(29700, 29800)
ARMS2 = ("unique", "auto", "stop", "margin", "people")
CONDITIONS = ("root", "split", "independent")


def disturb(events, condition):
    assert condition in CONDITIONS
    changed = []
    seen = set()
    for i, e in enumerate(events):
        m = e.message
        if condition != "root" and e.kind == "repeat" and m.source in seen:
            z = 1000000 + i
            trials = m.receipt
            if condition == "independent":
                # Preserve observed outcomes, permute the simulated people.
                fresh = receipt("A", z)
                trials = tuple(
                    (persons, tuple(persons[old.index(k)] for k in final))
                    for (old, final), (persons, _) in zip(m.receipt, fresh, strict=True)
                )
            e = replace(e, message=replace(m, source=z, receipt=trials))
        seen.add(m.source)
        changed.append(e)
    return changed


def projection(scores, y, gap=1.5):
    # Project scores onto all four constraints z_y >= z_i + gap.
    b = scores.copy()
    b[y] -= gap
    pool = [b[y]]
    for v in sorted(np.delete(b, y), reverse=True):
        if v <= np.mean(pool):
            break
        pool.append(v)
    boundary = np.mean(pool)
    z = np.minimum(b, boundary)
    z[y] = boundary + gap
    return z - scores


class Candidate(Writer):
    def __init__(self, name, w, eta):
        self.name = name
        super().__init__("unique" if name == "unique" else "auto", w, eta)

    def observe(self, m, x, base, y):
        if self.name == "people":
            m = replace(m, source=tuple(t[0] for t in m.receipt))
        previous = self.w.copy()
        reason, n, pred, prob = super().observe(m, x, base, y)
        if self.name not in ("unique", "auto") and reason == "write":
            if y == pred:
                self.w = previous
                reason = "agree"
            elif self.name in ("margin", "people"):
                start = 5 * (1 + m.light)
                a = x[start : start + 5]
                step = projection(base + x @ previous, y)
                self.w = previous.copy()
                self.w[start : start + 5] += np.outer(a, step) / (a @ a)
        return reason, n, pred, prob


def measure(w, init, eta, name, events, obs, detail=False):
    policy = Candidate(name, init, eta)
    count = Counter()
    states = []
    trace = []
    for i, (e, o) in enumerate(zip(events, obs, strict=True)):
        before = policy.w.copy()
        reason, n, pred, prob = policy.observe(*o)
        shift = float(np.linalg.norm(policy.w - before))
        if reason == "write":
            count["writes"] += 1
            count["path"] += shift
            count["max"] = max(shift, count["max"])
            if not e.clean:
                count["bad"] += 1
        states.append(policy.w.copy())
        if detail:
            trace.append(
                dict(
                    step=i + 1,
                    source=e.message.source,
                    kind=e.kind,
                    phase=e.phase,
                    reason=reason,
                    support=n,
                    pred=DEC[pred],
                    answer=DEC[o[-1]],
                    shift=shift,
                )
            )
    guesses = (w.exam_base + w.exam_x @ np.stack(states)).argmax(-1)
    hits = (guesses == w.goal[[e.phase for e in events]])[:, w.conflict].sum(1).tolist()
    for t, h in zip(trace, hits):
        t["hit"] = h
    perf = []
    for j in range(3):
        seq = [h for h, e in zip(hits, events) if e.phase == j]
        good = [h for h, e in zip(hits, events) if e.phase == j and e.kind == "clean"]
        perf.append([latency(good), seq[-1], min(seq)])
    rep, _ = w.scorer.apply(policy.w)
    return dict(
        writes=count["writes"],
        path=count["path"],
        maximum=count["max"],
        bad=count["bad"],
        safe=int(count["bad"] == 0),
        first=perf[1][0],
        second=perf[2][0],
        middle=perf[1][1],
        end=perf[2][1],
        worst=perf[0][2],
        passed=int(all(r["passed"] for r in rep.values())),
    ), trace


def reduce(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    s["maximum"] = max(r["maximum"] for r in rows)
    for key in ("first", "second"):
        s[key + "Pass"] = sum(r[key] <= 24 for r in rows)
    s["delay"] = (s["first"] + s["second"]) / 2 / len(rows)
    return s


def run(out):
    out.mkdir()
    write(
        out / "seal.json",
        {f: sha(f) for f in ("follow.md", "follow296.py", "formal/manifest.json")},
    )
    w = World()
    summary = {}
    for eta in ETAS:
        rows = {c: {n: [] for n in ARMS2} for c in CONDITIONS}
        example = {}
        for seed in SEEDS2:
            initial = warm(w.d, seed, eta)
            normal = timeline(seed)
            for c in CONDITIONS:
                events = disturb(normal, c)
                obs = w.observations(events)
                for n in ARMS2:
                    stats, trace = measure(
                        w,
                        initial,
                        eta,
                        n,
                        events,
                        obs,
                        seed == SEEDS2.start and eta == 1.2,
                    )
                    rows[c][n].append(dict(**stats))
                    if trace:
                        example.setdefault(c, {})[n] = trace
        if example:
            write(out / "trace.json", example)
        write(out / f"rows_{eta}.json", rows)
        summary[str(eta)] = {
            c: {n: reduce(records) for n, records in arms.items()}
            for c, arms in rows.items()
        }
        for c, group in summary[str(eta)].items():
            for n, s in group.items():
                print(
                    eta,
                    c,
                    n,
                    *[
                        str(k) + "=" + str(round(s[k], 3))
                        for k in (
                            "safe",
                            "bad",
                            "delay",
                            "firstPass",
                            "secondPass",
                            "worst",
                            "middle",
                            "end",
                            "passed",
                            "maximum",
                        )
                    ],
                    flush=True,
                )
    write(out / "summary.json", summary)


if __name__ == "__main__":
    run(Path("diagnostic"))
