from dataclasses import asdict
from pathlib import Path
import numpy as np
from world import World, timeline, warm, SEEDS, ETAS, DEC, read, write, sha, V5
from gate import Writer, ARMS


def seal():
    return {
        f: sha(f)
        for f in (
            "fresh.json",
            "plan.md",
            "world.py",
            "gate.py",
            "study296.py",
            "env.sh",
            "encode.sh",
            "cache/0.npz",
            "cache/0.json",
            "../v0295/research.npz",
            "../v0295/formal/seal.json",
            "../v0295/formal/cases.json",
        )
    }


def latency(values):
    for i in range(3, min(24, len(values)) + 1):
        if min(values[i - 3 : i]) >= 7:
            return i
    return 25


def simulate(world, arm, eta, initial, events, obs, trace=False, writer_class=Writer):
    writer = writer_class(arm, initial, eta)
    weights = []
    actions = []
    for e, o in zip(events, obs, strict=True):
        a = writer.observe(*o, **({"verified": e.clean} if arm == "teacher" else {}))
        actions.append(a)
        weights.append(writer.w.copy())
    # No test inputs until this run has ended.
    guesses = (world.exam_base + world.exam_x @ np.stack([initial, *weights])).argmax(
        -1
    )
    phase = np.array([0] + [e.phase for e in events])
    correct = guesses == world.goal[phase]
    hits = correct[:, world.conflict].sum(axis=1).tolist()
    steady = correct[:, ~world.conflict].sum(axis=1).tolist()
    count = dict.fromkeys(["write", "bad", "stale", "harm", "single", "repeat"], 0)
    phases = []
    trace_rows = []
    for i, (e, a) in enumerate(zip(events, actions), 1):
        reason, support, pred, prob = a
        if reason == "write":
            count["write"] += 1
            if not e.clean:
                count["bad"] += 1
                count[e.kind] += 1
                count["harm"] += int(hits[i] < hits[i - 1])
        if trace:
            trace_rows.append(
                dict(
                    step=i,
                    reason=reason,
                    support=support,
                    pred=DEC[pred],
                    prob=prob,
                    answer=DEC[obs[i - 1][-1]],
                    hit=hits[i],
                    same=steady[i],
                )
            )
    for j in range(3):
        idx = [i for i, e in enumerate(events, 1) if e.phase == j]
        independent = [hits[i] for i in idx if events[i - 1].kind == "clean"]
        change = next(i for i in idx if events[i - 1].kind == "correction")
        burst = next(i for i in idx if events[i - 1].kind == "repeat")
        assert len(independent) >= 23
        phases.append(
            dict(
                last=hits[idx[-1]],
                minimum=min(hits[i] for i in idx),
                latency=latency(independent),
                preBurst=hits[burst - 1],
                before=hits[change - 1],
                after=hits[change],
                later=hits[idx[-1]],
                n=len(independent),
            )
        )
    return (
        writer.w,
        dict(
            **count,
            initial=hits[0],
            phases=phases,
            same=steady[-1],
            sameMin=min(steady),
        ),
        trace_rows,
    )


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)

    phases = []
    for j in range(3):
        part = [r["phases"][j] for r in rows]
        phases.append(
            {k: sum(v[k] for v in part) for k in part[0]}
            | dict(adapt=sum(v["latency"] <= 24 for v in part))
        )
    keys = "write bad single repeat stale harm initial same sameMin pass22 pass26 pass28".split()
    return {k: total(k) for k in keys} | dict(
        safe=sum(r["bad"] == 0 for r in rows),
        phases=phases,
        delay=sum(p["latency"] for p in phases[1:]) / (len(rows) * 2),
    )


def verdict(s, worse):
    a = s["1.2"]["auto"]
    u = s["1.2"]["unique"]
    lock = s["1.2"]["locked"]
    return dict(
        safe=a["safe"] >= 95 and a["bad"] < u["bad"],
        speed=all(p["adapt"] >= 90 for p in a["phases"][1:])
        and a["delay"] < lock["delay"]
        and a["delay"] <= u["delay"] + 4,
        fixed=s["fixed"] == 28 and not worse,
    )


def regression(cases):
    worse = []
    for g, case in read(V5 / "formal/cases.json").items():
        assert cases[g]["bank"] == case["bank"]
        if "_purple" in g:
            continue
        for r, t in zip(case["rows"], cases[g]["rows"], strict=True):
            assert r["query"] == t["query"]
            expected = r["i"] if r["kind"] == "true" else None
            if r["out"]["sleep"] == expected and t["out"]["sleep"] != expected:
                worse.append([g, r["i"], r["kind"]])
    return worse


def run(out):
    out.mkdir()
    lock = seal()
    write(out / "seal.json", lock)
    world = World()
    metrics = {}
    for eta in ETAS:
        results = {a: [] for a in ARMS}
        weights = {a: [] for a in ARMS}
        trace = {}
        for seed in SEEDS:
            td = eta == 1.2 and seed == SEEDS.start
            events = timeline(seed)
            obs = world.observations(events)
            initial = warm(world.d, seed, eta)
            if td:
                write(out / "events.json", [asdict(e) for e in events])
            for arm in ARMS:
                w, r, log = simulate(world, arm, eta, initial, events, obs, td)
                if td:
                    trace[arm] = log
                weights[arm].append(w)
                results[arm].append(dict(seed=seed, **r))
        if trace:
            write(out / "trace.json", trace)
        path = out / f"weights_{eta}.npz"
        np.savez(path, **weights)
        with np.load(path) as z:
            for arm in ARMS:
                for r, w in zip(results[arm], z[arm], strict=True):
                    fixed = eta == 1.2 and arm == "auto" and r["seed"] == SEEDS.start
                    report, cases = world.scorer.apply(w, fixed)
                    assert len(report) == 28
                    passed = [v["passed"] for v in report.values()]
                    r.update(
                        pass22=all(passed[:22]),
                        pass26=all(passed[:26]),
                        pass28=all(passed),
                    )
                    if fixed:
                        worse = regression(cases)
                        write(out / "worse.json", worse)
                        write(out / "report.json", report)
                        write(out / "cases.json", cases)
                        metrics["fixed"] = sum(passed)
                        print(
                            "fixed",
                            sum(passed),
                            "worse",
                            len(worse),
                            [g for g, v in report.items() if not v["passed"]],
                        )
                        y = world.decisions(w)[2, world.d.count :][world.idx]
                        write(
                            out / "exam.json",
                            [
                                dict(
                                    text=t,
                                    meaning=k,
                                    base=DEC[int(b.argmax())],
                                    goal=DEC[g],
                                    decision=DEC[h],
                                )
                                for (t, k), b, g, h in zip(
                                    zip(world.probe, [DEC[i] for i in world.goal[1]]),
                                    world.exam_base,
                                    world.goal[0],
                                    y,
                                )
                            ],
                        )
        metrics[str(eta)] = {a: summary(v) for a, v in results.items()}
        for a, s in metrics[str(eta)].items():
            print(
                eta,
                a,
                "writes",
                s["write"],
                "bad",
                s["bad"],
                "safe",
                s["safe"],
                "harm",
                s["harm"],
                "delay",
                s["delay"],
                "adapt/end",
                [(p["adapt"], p["last"]) for p in s["phases"]],
                "pass",
                s["pass22"],
                s["pass26"],
                s["pass28"],
                flush=True,
            )
        write(out / f"results_{eta}.json", results)
    metrics["criteria"] = verdict(metrics, worse)
    print(metrics["criteria"])
    write(out / "summary.json", metrics)
    assert seal() == lock
    write(out / "manifest.json", {p.name: sha(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    run(Path("formal"))
