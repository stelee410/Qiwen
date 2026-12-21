"""Select one compact rank-one expert delta inside the final layer of each live 35B probe."""

import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from bench import usage
from plastic22 import ZERO

from common_night import check, get, log, save, sha, stamp
from extra import Sized
from route_gate import choose, classify, vector


def freeze():
    assert not Path("live_plan.json").exists()
    save(
        "live_plan.json",
        {
            "time": stamp(),
            "jobs": [[711, 128], [711, 86], [912, 128], [912, 86]],
            "inputs": {
                p: sha(p)
                for p in (
                    "route_plan.json",
                    "route_gate.py",
                    "route_cases.json",
                    "live_gate.py",
                    "../phase13/items.json",
                )
            },
            "protocol": "Engineering replication of route_gate. Use each even-indexed pair in each of the 4 panels (64 prompts). Cold independent process per order and profile. For each prompt select only once at the final layer before the final token down projection, with teacher alerts locked from the archived trace. Fixed round 500 weights during prefill. No test label, question group or branch name sent to the switch. Two static round-500 passes bracketing five dynamic passes. Exact parity checked against held and current scores recomputed from identical final-layer inputs at each profile. Compare the 128-slot chunk-16 run against archived offline scores. 86 slots with chunk 7 is a separate deployment profile and cannot isolate capacity. End-to-end timing includes tokenizer and instrumentation. No free generation.",
            "criterion": "Exact per-score parity and route decisions for every probe at each profile, including selected fresh weights when alarms fire. Exact parity with offline selection at 128 slots. The 86-slot profile must stay below 8 GiB of peak physical process memory. Record discrepancies without changing parameters.",
        },
    )


def panel():
    data = {**get("route_cases.json"), "guard": get("../phase13/items.json")["guard"]}
    return [
        (k, i, r["question"], r["q"])
        for k, rows in data.items()
        for i, r in enumerate(rows)
        if i % 4 < 2
    ]


def read_weights(seed, b, source):
    p = Path(
        f"drift-{seed}-same-05.npz" if b == "start" else f"drift-{seed}-{b}-10.npz"
    )
    assert sha(p) == source
    with np.load(p) as z:
        return z["delta"]


class Switch:
    def __init__(self, delta, hook, center, means, alerts, old, new):
        self.delta = delta
        self.hook = hook
        self.center = center
        self.means = means
        self.alerts = alerts
        self.old = mx.array(old)
        self.new = mx.array(new)
        mx.eval(self.old, self.new)
        self.decisions = []

    def __call__(self, x, indices, *args, **kw):
        selected = False
        if self.hook.enabled:
            raw = np.asarray(self.hook.x.view(mx.uint16)).copy()
            assert raw.shape[0:2] == (1, 1)
            category = classify(vector(raw), self.center, self.means)[0]
            selected = choose("detected", [category], self.alerts)[0]
            self.decisions.append([category, selected])
        self.delta.a = self.new if selected else self.old
        return self.delta(x, indices, *args, **kw)


def measure(m, queries):
    m.prefix = None
    times = []
    out = []
    tails = []
    for _, _, q, text in queries:
        check()
        begin = time.perf_counter()
        v = m.probe(q, text)
        times.append(time.perf_counter() - begin)
        out.append(v["pair"].tolist())
        tails.append(v["tail"])
    return {"seconds": times, "scores": out}, np.stack(tails)


def run(seed, slots):
    check()
    plan = get("live_plan.json")
    dest = Path(f"live-{seed}-{slots}.json")
    assert not dest.exists() and [seed, slots] in plan["jobs"]
    assert all(sha(name) == tag for name, tag in plan["inputs"].items())
    meta = Path(f"route-{seed}.json")
    ref = get(meta)
    assert ref["sha"] == sha(meta.with_suffix(".npz")) and ref["plan"] == sha(
        "route_plan.json"
    )
    with np.load(meta.with_suffix(".npz")) as z:
        center, means = z["center"], z["means"]
    queries = panel()
    assert len(queries) == 64
    old = read_weights(seed, "start", ref["sources"]["start"])
    m = Sized(slots)
    try:
        m.chunk = 16 if slots == 128 else 7
        warm = get("../phase13/items.json")["guard_dev"][:4]
        m.use(ZERO)
        baseline = m.full(warm)
        m.use(old)
        before, tails = measure(m, queries)
        routes = classify(vector(tails), center, means)
        assert m.repeat(tails) == before["scores"]
        branches = {}
        order = ["same", "flip0", "flip1", "flip2", "flip3"]
        if seed == 912:
            order.reverse()
        for b in order:
            check()
            alerts = ref["results"][b]["alerts"]
            new = read_weights(seed, b, ref["sources"][b])
            switch = Switch(m.delta, m.hook, center, means, alerts, old, new)
            m.patch.op = switch
            try:
                item, hidden = measure(m, queries)
            finally:
                m.patch.op = m.delta
            assert len(switch.decisions) == len(queries)
            same = np.array_equal(hidden, tails)
            m.use(new)
            latest = m.repeat(tails)
            mask = choose("detected", routes, alerts)
            expected = [
                (latest if enabled else before["scores"])[i]
                for i, enabled in enumerate(mask)
            ]
            offline = [
                ref["results"][b]["arms"]["detected"][k]["scores"][i]
                for k, i, _, _ in queries
            ]
            item.update(
                decisions=switch.decisions,
                hidden_equal=same,
                current=latest,
                expected=expected,
                offline=offline,
            )
            branches[b] = item
            log(
                "live",
                seed,
                slots,
                b,
                "new",
                sum(mask),
                "exact",
                item["scores"] == expected,
                "archived",
                item["scores"] == offline,
            )
            del switch, new, hidden
        m.use(old)
        after, last = measure(m, queries)
        m.use(ZERO)
        rollback = m.full(warm) == baseline
        save(
            dest,
            {
                "time": stamp(),
                "seed": seed,
                "pid": os.getpid(),
                "slots": slots,
                "chunk": m.chunk,
                "memory": usage(),
                "plan": sha("live_plan.json"),
                "offline_record": sha(meta),
                "routes": routes,
                "before": before,
                "after": after,
                "rollback": rollback,
                "same_tails": bool(np.array_equal(tails, last)),
                "branches": branches,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
