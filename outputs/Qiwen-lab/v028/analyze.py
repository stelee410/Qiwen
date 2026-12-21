"""Read-only scoring. Gold labels stay outside all test workers."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from episodes import SCENES
from facts import KEYS
from run import HERE, digest, dump, packet


def read(p):
    return json.loads(p.read_text())


def hashes(root, entries):
    for rel, h in entries.items():
        if digest(root / rel) != h:
            raise ValueError(f"Changed evidence: {rel}")


def count(rows):
    return {
        "n": len(rows),
        "correct": sum(
            x["action"] == y["action"] for x, y in rows if y["action"] is not None
        ),
        "key": sum(x["key"] is not None and x["key"] == y["key"] for x, y in rows),
        "issued": sum(x["key"] is not None for x, y in rows),
        "exact": sum(
            x.get("value") is not None and x["value"] == y.get("value") for x, y in rows
        ),
        "error": sum(
            x.get("value") is not None and x["value"] != y.get("value") for x, y in rows
        ),
    }


def first(root):
    hashes(root, read(root / "manifest.json"))
    seal = read(root / "seal.json")
    hashes(HERE, seal["code"])
    assert digest(root / "episodes.json") == seal["dataset"]
    d = read(root / "episodes.json")
    train = d["train"]
    records = {m: read(root / (m + ".json")) for m in ["train", *"ABCD"]}
    assert len({r["pid"] for r in records.values()}) == 5
    assert all(records[m]["base"] == records["A"]["base"] for m in "BCD")
    assert len(set(d["queries"])) == 112 and len(set(train)) == 44
    for m, r in records.items():
        raw = json.dumps(packet(m, d), ensure_ascii=False).encode()
        assert r["packet_sha"] == hashlib.sha256(raw).hexdigest()
        assert len(r["runs"]) == 6
        assert sorted(r["files"]) == (
            [f"{i}.npz" for i in range(6)] if m in ("C", "D") else []
        )
        assert r["mode"] == m and r["received"] == list(packet(m, d))
    for t, trial in enumerate(d["trials"]):
        learn = trial["lessons"]
        assert Counter(i for a, i in learn) == Counter([*range(24), *([-1] * 20)])
        assert Counter(a for a, i in learn) == Counter({i: 11 for i in range(4)})
        assert len({row["value"] for row in trial["facts"].values()}) == 24
        assert all(
            trial["facts"][KEYS[i]]["text"] == q
            and trial["facts"][KEYS[i]]["action"] == a
            for q, (a, i) in zip(train, learn, strict=True)
            if i >= 0
        )
        for q, y in zip(d["queries"], trial["gold"], strict=True):
            assert (q in train) == (y["kind"] == "repeat")
            if y["key"] is not None:
                f = trial["facts"][y["key"]]
                assert f["value"] == y["value"] and f["action"] == y["action"]
        p = root / "weights" / f"{t}.npz"
        assert (
            digest(p)
            == records["train"]["runs"][t]["digest"]
            == records["C"]["files"][p.name]
            == records["D"]["files"][p.name]
        )
        with np.load(p, allow_pickle=False) as w:
            assert set(w.files) == {"w", "v", "b", "c"}
            assert [w[k].shape for k in ("w", "b", "v", "c")] == [
                (2176, 7680),
                (2176,),
                (28, 2176),
                (28,),
            ]
            assert all(
                x.dtype == np.float32 and np.isfinite(x).all() for x in w.values()
            )
        for m in "ABCD":
            row = records[m]["runs"][t]
            assert len(row["pred"]) == 112
            assert row["direct"] == [
                trial["facts"][key]["value"] if m in "BD" else None for key in KEYS
            ]
            for x in row["pred"]:
                assert x["value"] == (
                    trial["facts"][x["key"]]["value"]
                    if m in "BD" and x["key"]
                    else None
                )

    def pairs(m, t):
        arm = "C" if m == "swap" else m
        return list(
            zip(
                records[arm]["runs"][(t + int(m == "swap")) % 6]["pred"],
                d["trials"][t]["gold"],
                strict=True,
            )
        )

    rows = {}
    for mode in ("A", "B", "C", "D", "swap"):
        allrows = [p for t in range(6) for p in pairs(mode, t)]
        rows[mode] = {
            k: count([(x, y) for x, y in allrows if y["kind"] == k])
            for k in ("repeat", "rewrite", "clue", "transfer", "guard")
        }
        eligible = [
            x["action"] != y["action"]
            for (x, y), (a, _) in zip(
                allrows, [p for t in range(6) for p in pairs("A", t)], strict=True
            )
            if y["kind"] == "guard" and a["action"] == y["action"]
        ]
        rows[mode].update(
            lost=sum(eligible),
            eligible=len(eligible),
            per_history=[
                sum(
                    x["action"] == y["action"]
                    for x, y in pairs(mode, t)
                    if y["kind"] == "rewrite"
                )
                for t in range(6)
            ],
        )
    a, c, w = [rows[m] for m in ("A", "C", "swap")]
    wins = sum(
        t > max(i, j)
        for t, i, j in zip(
            c["per_history"], a["per_history"], w["per_history"], strict=True
        )
    )
    gap = (
        c["rewrite"]["correct"] - max(a["rewrite"]["correct"], w["rewrite"]["correct"])
    ) / 144
    return {
        "results": rows,
        "win_count": wins,
        "primary": gap >= 0.20 and wins >= 5,
        "transfer_and_retention": (c["transfer"]["correct"] - a["transfer"]["correct"])
        / 96
        >= 0.10
        and c["lost"] / c["eligible"] <= 0.05,
        "processes": {
            k: [v["pid"], v["seconds"], v["peak_bytes"]] for k, v in records.items()
        },
    }


def extra():
    root = HERE / "followup"
    hashes(root, read(root / "manifest.json"))
    hashes(HERE, read(root / "seal.json"))
    data = read(HERE / "first/episodes.json")
    run = read(root / "probe.json")
    seq = read(root / "probes.json")
    top = read(root / "retrieval.json")["nearest"]
    assert len(seq) == len(top) == len(run["gate"]) == 136
    assert not set(data["train"]) & {q for _, q, _ in seq}
    assert len({q for _, q, _ in seq}) == len(seq)
    assert (
        len(
            {
                run["pid"],
                read(root / "retrieval.json")["pid"],
                read(root / "fit.json")["pid"],
            }
        )
        == 3
    )
    assert run["files"] == [f"{i}.npz" for i in range(6)] + ["gate.npz"]
    rows = {}
    for mode in ["base", "plain", "gated", "nearest"]:
        by = {}
        for t, trial in enumerate(data["trials"]):
            events = [r for r in trial["lessons"] if r[1] >= 0]
            for n, (kind, q, idx) in enumerate(seq):
                if kind == "fresh":
                    # Match authored clue to training event by its stable scene, never in inference.
                    name = SCENES.splitlines()[idx].split("|")[0]
                    (i,) = [
                        i for i, text in enumerate(data["train"]) if name + "」" in text
                    ]
                    a, k = trial["lessons"][i]
                    y = {"action": a, "key": KEYS[k]}
                elif kind in ("subtract", "foil"):
                    y = {"action": idx, "key": None}
                else:
                    y = trial["gold"][idx]
                    assert q == data["queries"][idx]
                if mode == "nearest":
                    if kind not in ("clue", "fresh"):
                        continue
                    a, k = events[top[n]]
                    x = {"action": a, "key": KEYS[k]}
                elif mode == "base":
                    x = {"action": run["base"][n], "key": None}
                else:
                    x = run["arms"][t][mode][n]
                by.setdefault(kind, []).append((x, y, run["base"][n]))
        rows[mode] = {
            k: dict(
                **count([(x, y) for x, y, b in group]),
                lost=sum(b == y["action"] != x["action"] for x, y, b in group),
            )
            for k, group in by.items()
        }
    return rows


if __name__ == "__main__":
    import sys

    replication = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "first"
    result = first(replication)
    if replication.resolve() == (HERE / "first").resolve():
        result["additional"] = extra()
    dump(replication.parent / (replication.name + "-results.json"), result)
    print("primary", result["primary"], "joint", result["transfer_and_retention"])
