import json
import tempfile
import time
from pathlib import Path

import numpy as np
from bench import swap, usage

from memory8 import Coach, Ledger
from weights import HERE, INITIAL, WORK, Runtime, bank, decode, encode, train


def plans(rt):
    pool = rt.groups["feedback"]
    preds = rt.evaluate(pool, INITIAL)
    ok = {i for i, p in zip(pool, preds) if rt.correct(i, p)}
    missed = sorted(set(pool) - ok)
    for seed in range(170, 175):
        rng = np.random.default_rng(seed)
        wrong = rng.permutation(missed).tolist()
        mixed = []
        for i in wrong:
            for j in (i ^ 1, i ^ 2, i ^ 3):
                if j in ok and j not in mixed:
                    mixed.extend([i, j])
                    break
            if len(mixed) == 24:
                break
        for name, ids in [
            ("mistakes", wrong[:24]),
            ("paired", mixed),
            ("random", rng.permutation(pool)[:24].tolist()),
        ]:
            assert len(set(ids)) == len(ids) == 24
            yield {
                "seed": seed,
                "mode": name,
                "ids": ids,
                "failed": sum(i not in ok for i in ids),
                "pool_misses": len(missed),
            }


def trial(rt, path, plan, reference):
    coach = Coach(rt, path, reference)
    trace = []
    for start in range(0, 24, 6):
        previews = []
        for i in plan["ids"][start : start + 6]:
            before = rt.correct(i, rt.one(i, bank(coach.log.current()[2])))
            t = time.perf_counter()
            if not coach.teach(str(i), rt.example(i)):
                raise ValueError("duplicate")
            ms = (time.perf_counter() - t) * 1000
            after = rt.correct(i, rt.one(i, bank(coach.preview)))
            previews.append({"i": i, "before": before, "after": after, "ms": ms})
        coach.start()
        chunks = []
        while coach.job:
            t = time.perf_counter()
            result = coach.tick()
            chunks.append((time.perf_counter() - t) * 1000)
            if len(chunks) == 5:
                # Insert a real foreground inference between validation slices.
                v, rev, current = coach.log.current()
                assert coach.tick(busy=True) is None
                rt.one(plan["ids"][start], bank(current))
                assert (v, rev) == coach.log.current()[:2]
        trace.append(dict(**result, previews=previews, max_tick_ms=max(chunks)))
    version, _, final = coach.log.current()
    coach.log.close()
    restart = Ledger(path)
    assert encode(restart.current()[2]) == encode(final)
    restart.close()
    return dict(**plan, trace=trace, version=version), final


def grade(rt, state):
    out = {}
    for split in ("old_exam", "new_exam"):
        ids = rt.groups[split]
        pairs = rt.evaluate(ids, state)
        out[split] = {
            "pairs": pairs,
            "passed": [rt.correct(i, p) for i, p in zip(ids, pairs)],
        }
    return out


def main():
    start = time.perf_counter()
    before = swap()
    rt = Runtime()
    try:
        for i in range(len(rt.rows)):
            if rt.one(i, None) != rt.raw["top"][2 * i : 2 * i + 2].tolist():
                raise ValueError(("cache mismatch", i))
        val = rt.groups["old_val"] + rt.groups["new_val"]
        ref = [rt.correct(i, p) for i, p in zip(val, rt.evaluate(val, INITIAL))]
        print("validation", sum(ref[:32]), sum(ref[32:]))
        dest = HERE / "snapshots"
        dest.mkdir(exist_ok=True)
        results = []
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            for plan in plans(rt):
                tag = f"{plan['mode']}-{plan['seed']}"
                record, final = trial(rt, Path(tmp) / (tag + ".db"), plan, ref)
                (dest / (tag + ".npz")).write_bytes(encode(final))
                results.append(record)
                print(
                    tag,
                    record["version"],
                    record["trace"][-1]["old"],
                    record["trace"][-1]["new"],
                    round(time.perf_counter() - start, 1),
                )
        # All decisions have finished before reading the blind scores.
        baseline = grade(rt, INITIAL)
        for item in results:
            tag = f"{item['mode']}-{item['seed']}"
            state = decode((dest / (tag + ".npz")).read_bytes())
            item["final"] = grade(rt, state)
            samples = [rt.example(i) for i in item["ids"]]
            item["direct"] = grade(rt, train(INITIAL, samples))
            item["unfiltered"] = grade(rt, train(INITIAL, [rt.anchor, *samples]))
            print(
                tag,
                [sum(item["final"][s]["passed"]) for s in baseline],
                round(time.perf_counter() - start, 1),
            )
        report = {
            "seconds": time.perf_counter() - start,
            "usage": usage(),
            "swap": [before, swap()],
            "validation": ref,
            "baseline": baseline,
            "trials": results,
        }
        (HERE / "trials.json").write_text(json.dumps(report, ensure_ascii=False))
        print(report["usage"])
    finally:
        rt.close()


if __name__ == "__main__":
    main()
