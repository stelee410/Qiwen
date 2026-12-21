import os
import sys

import numpy as np
from bench import REV, swap, usage
from capture22 import read
from plastic22 import ZERO, Brain, fit, load_signals, lost, metrics
from plastic22 import sha as ahash

from common_night import WORK, check, get, log, npwrite, save, sha, stamp

FIELDS = ["x", "p", "u", "ids"]


def makebank(z):
    return {
        **{k: np.zeros((128, *z[k].shape[1:]), dtype=z[k].dtype) for k in FIELDS},
        "direction": z["direction"],
        "labels": np.zeros(128, np.int32),
        "keys": np.full(64, -1),
    }


def put(bank, z, i, slot, idx, flip):
    for k in FIELDS:
        bank[k][2 * slot : 2 * slot + 2] = z[k][i : i + 2]
    bank["labels"][2 * slot : 2 * slot + 2] = [flip ^ 1, flip]
    bank["keys"][slot] = idx


def refit(bank, sparse=False):
    ix = np.repeat(bank["keys"] >= 0, 2).nonzero()[0]
    a = fit(bank, ix, bank["labels"][ix])
    if sparse:
        a[np.argsort(np.linalg.norm(a, axis=1))[:-8]] = 0
    return a


def slot_for(mode, count, g, t, rng):
    if mode == "recent":
        return (t - 1) % 64
    j = count[g] - 1
    # Include the new pair for immediate teaching. Reservoir acceptance
    # determines which 16 actually survive for this group.
    n = j if j < 16 else int(rng.integers(j + 1))
    return g * 16 + n if n < 16 else None


def grade(m, rows, signals, keys):
    return {k: metrics(rows[k], m.repeat(signals[k]["tail"])) for k in keys}


def result(rows, base, state):
    return {
        "new": state["transfer"]["hits"],
        "old": state["guard"]["hits"],
        "loss": lost(rows["guard"], base["guard"], state["guard"]),
        "pairs": state["transfer"]["paired"],
    }


def solve(mode, seed, stage):
    check()
    plan = get("plan.json")
    info = get("signals.json")
    assert info["tag"] == plan["stream"] == sha("stream.json") and info["rev"] == REV
    name = f"{mode}-{seed}"
    path = lambda s: f"{name}-{s:02}"
    rows = read()
    signals = load_signals(rows)
    del signals["train"]
    m = Brain()
    try:
        sets = ["dev", "guard_dev", "transfer", "guard"]
        base = grade(m, rows, signals, sets)
        for k in sets:
            assert base[k]["scores"] == signals[k]["pair"].tolist()
        rng = np.random.default_rng(seed)
        noisy = np.random.default_rng(seed + 1000).integers(2, size=1000)
        order = np.arange(1000)
        if mode in ("mix", "randomorder", "active", "coverage"):
            np.random.default_rng(seed + 2000).shuffle(order)
        within = [order[order // 250 == i] for i in range(4)]
        if mode == "matched":
            from ordercheck import matched_steps

            schedule = matched_steps(seed)
            order = [s[0] for s in schedule]
        count = [0] * 4
        best = base["dev"]["hits"]
        keep = ZERO.copy()
        selected = 0
        previous = base
        restored = 0
        trace = []
        steps = []
        bank = None
        last = -1
        if stage > 0:
            p = path(stage - 1)
            prev = get(p + ".json")
            assert (
                prev["sha"] == sha(p + ".npz")
                and prev["pid"] != os.getpid()
                and prev["tag"] == plan["stream"]
            )
            with np.load(p + ".npz", allow_pickle=False) as z:
                bank = {k: z[k] for k in FIELDS + ["labels", "direction", "keys"]}
                keep = z["keep"]
            count = prev["count"]
            rng.bit_generator.state = prev["rng"]
            selected = prev["selected"]
            previous = prev["retained"]
            best = previous["dev"]["hits"]
            m.use(keep)
            for k in ["transfer", "guard"]:
                scores = m.full(rows[k])
                if scores != previous[k]["scores"]:
                    raise ValueError("restart mismatch " + k)
                restored += len(scores)
            log(name, stage, "restored", restored, selected)
        else:
            trace.append(
                {
                    "t": 0,
                    "live": result(rows, base, base),
                    "saved": result(rows, base, base),
                    "selected": 0,
                    "experts": 0,
                    "peak": usage()["peak_physical"],
                }
            )
        start = stage * 100 if mode == "main" else 0
        end = (
            min(1000, start + 100)
            if mode == "main"
            else (400 if mode in ("active", "randomorder", "coverage") else 1000)
        )
        if mode == "main" and stage == 10:
            end = start
        current = keep
        deficit = [4] * 4
        for t in range(start + 1, end + 1):
            check()
            idx = int(order[t - 1])
            if mode == "coverage" and (t - 1) % 50 < 32:
                g = ((t - 1) % 50) % 4
                idx = int(within[g][count[g]])
            elif mode in ("active", "coverage"):
                g = max(
                    (k for k in range(4) if count[k] < 250),
                    key=lambda k: (deficit[k], -count[k]),
                )
                idx = int(within[g][count[g]])
            g = idx // 250
            count[g] += 1
            part = idx // 50
            if last != part:
                shard = WORK / f"signal{part:02}.npz"
                if sha(shard) != info["hashes"][part]:
                    raise ValueError("shard")
                with np.load(shard) as f:
                    z = {k: f[k] for k in FIELDS + ["direction"]}
                assert np.array_equal(z["direction"], m.direction)
                last = part
            if bank is None:
                bank = makebank(z)
            flip = int(noisy[idx]) if mode == "noise" else int(mode == "reverse")
            if mode == "matched":
                _, position, accept = schedule[t - 1]
                slot = position if accept else None
            else:
                slot = slot_for(mode, count, g, t, rng)
            # If rejected, use a transient copy of one slot then restore it.
            temp = slot is None
            if temp:
                slot = position if mode == "matched" else g * 16 + int(rng.integers(16))
                row = slice(2 * slot, 2 * slot + 2)
                old = {k: bank[k][row].copy() for k in FIELDS + ["labels"]}
                key = bank["keys"][slot]
            put(bank, z, idx % 50 * 2, slot, idx, flip)
            current = refit(bank, mode == "sparse")
            m.use(current)
            steps.append([idx, slot, not temp, ahash(current)])
            if temp:
                for k, v in old.items():
                    bank[k][row] = v
                bank["keys"][slot] = key
            if t % 50:
                continue
            live = grade(m, rows, signals, sets)
            deficit = [8 - v for v in live["dev"]["group"]]
            mature = refit(bank, mode == "sparse")
            m.use(mature)
            trial = grade(m, rows, signals, sets) if temp else live
            loss = lost(rows["guard_dev"], base["guard_dev"], trial["guard_dev"])
            if trial["dev"]["hits"] > best and loss * 20 < base["guard_dev"]["hits"]:
                best = trial["dev"]["hits"]
                keep = mature.copy()
                selected = t
                previous = trial
            point = {
                "t": t,
                "live": result(rows, base, live),
                "saved": result(rows, base, previous),
                "trial": result(rows, base, trial),
                "selected": selected,
                "experts": int(np.any(keep, axis=1).sum()),
                "live_experts": int(np.any(current, axis=1).sum()),
                "peak": usage()["peak_physical"],
                "dev_loss": loss,
                "dev": trial["dev"]["hits"],
                "count": count.copy(),
                "scores": live,
                "candidate": trial,
            }
            trace.append(point)
            log(name, t, point["live"], point["saved"], selected)
        m.use(keep)
        speed = m.speed()
        target = path(stage)
        from pathlib import Path

        npwrite_path = Path(target + ".npz")
        npwrite(npwrite_path, keep=keep, current=current, **bank)
        save(
            target + ".json",
            {
                "pid": os.getpid(),
                "mode": mode,
                "seed": seed,
                "stage": stage,
                "tag": info["tag"],
                "rev": REV,
                "time": stamp(),
                "count": count,
                "selected": selected,
                "retained": previous,
                "trace": trace,
                "steps": steps,
                "restored": restored,
                "rng": rng.bit_generator.state,
                "bank_bytes": sum(v.nbytes for v in bank.values()),
                "speed": speed,
                "sha": sha(npwrite_path),
                "memory": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    solve(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
