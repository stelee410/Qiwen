"""Retrospective only. Run from v0296 with env.sh sourced."""

from collections import OrderedDict
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from study296 import (
    ARMS,
    SEEDS,
    ETAS,
    DEC,
    World,
    warm,
    timeline,
    simulate,
    seal,
    read,
    write,
    sha,
)
from world import effect


def lookup(w0, obs, world):
    # Same source and version policy and same three-of-four support as the main arm.
    # Store the last confirmed output per group, without any gradient updates.
    recent = OrderedDict()
    table = {}
    states = []
    predictions = []
    for m, x, b, y in obs:
        key = (m.light, int(x[:5].argmax()))
        predictions.append(DEC[table.get(key, int((b + x @ w0).argmax()))])
        if m.source not in recent or recent[m.source][0] < m.version:
            recent.pop(m.source, None)
            recent[m.source] = (m.version, key, y)
            if len(recent) > 64:
                recent.popitem(last=False)
            last = [a for _, k, a in recent.values() if k == key][-4:]
            if last.count(y) >= 3:
                table[key] = y
        states.append(table.copy())
    initial = (world.exam_base + world.exam_x @ w0).argmax(1)
    buckets = world.exam_x[:, :5].argmax(1)
    answers = np.array(
        [
            [state.get((2, int(k)), a) for k, a in zip(buckets, initial)]
            for state in states
        ]
    )
    return predictions, answers


def score(events, pred, hits, same):
    # Targets come from current simulated ground truth, including when the message is wrong.
    groups = {"purple": [], "old": [], "clean": []}
    for e, p in zip(events, pred, strict=True):
        light = e.message.light
        goal = effect((0 if e.phase == 1 else 2) if light == 2 else light, e.meaning)
        groups["purple" if light == 2 else "old"].append(int(p == goal))
        if e.kind == "clean":
            groups["clean"].append(int(p == goal))
    assert [len(x) for x in groups.values()] == [120, 120, 93]
    return dict(
        **{k: sum(v) for k, v in groups.items()},
        probe=int(sum(hits)),
        steady=int(sum(same)),
    )


def analyze(world, eta):
    original = read(f"formal/results_{eta}.json")
    rows = {arm: [] for arm in (*ARMS, "lookup")}
    with np.load(f"formal/weights_{eta}.npz") as saved:
        for i, seed in enumerate(SEEDS):
            events = timeline(seed)
            obs = world.observations(events)
            init = warm(world.d, seed, eta)
            for a in ARMS:
                weights, r, t = simulate(world, a, eta, init, events, obs, True)
                np.testing.assert_array_equal(weights, saved[a][i])
                assert all(original[a][i][k] == v for k, v in r.items())
                rows[a].append(
                    score(
                        events,
                        [z["pred"] for z in t],
                        [z["hit"] for z in t],
                        [z["same"] for z in t],
                    )
                )
            preds, answers = lookup(init, obs, world)
            good = answers == world.goal[[e.phase for e in events]]
            rows["lookup"].append(
                score(
                    events,
                    preds,
                    good[:, world.conflict].sum(1),
                    good[:, ~world.conflict].sum(1),
                )
            )
    size = dict(purple=120, old=120, clean=93, probe=240 * 8, steady=240 * 12)
    pct = {
        a: {
            k: round(sum(r[k] for r in series) * 100 / (n * len(series)), 4)
            for k, n in size.items()
        }
        for a, series in rows.items()
    }
    paired = {}
    for baseline in ("unique", "lookup"):
        paired[baseline] = {}
        for k in size:
            diff = [
                x[k] - y[k] for x, y in zip(rows["auto"], rows[baseline], strict=True)
            ]
            paired[baseline][k] = [
                sum(d > 0 for d in diff),
                diff.count(0),
                sum(d < 0 for d in diff),
            ]
    print(eta, pct, paired)
    return dict(pct=pct, auto_win_tie_loss=paired, rows=rows)


if __name__ == "__main__":
    assert seal() == read("formal/seal.json")
    for f, h in read("formal/manifest.json").items():
        assert sha(Path("formal") / f) == h
    w = World()
    write(
        Path(__file__).with_suffix(".json"), {str(eta): analyze(w, eta) for eta in ETAS}
    )
