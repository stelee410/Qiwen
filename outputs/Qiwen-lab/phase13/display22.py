"""Verify independently restarted outputs and expose only measured quantities to the lab."""

import json
from itertools import pairwise

from capture22 import read
from dataset22 import NAMES, ROOT, digest
from plastic22 import eligible, lost, metrics, save


def get(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def summary():
    data = read()
    live = get("live")
    runs = get("controls")["runs"]
    restarts = [get("reboot_B"), get("reboot_C")]
    if len({r["pid"] for r in [live, *restarts]}) != 3:
        raise ValueError("not independent")
    if any(r["dataset"] != digest(data) for r in [live, *restarts, get("controls")]):
        raise ValueError("splits")
    tests = ["transfer", "guard", "final"]
    ends = live["endpoints"]
    for r, arm in zip(restarts, ["A", "C"], strict=True):
        for k in tests:
            if ends[arm][k] != r[k] or r[k] != metrics(data[k], r[k]["scores"]):
                raise ValueError("restart mismatch")
    curve = live["curve"]
    best = -1
    for p in curve:
        loss = lost(data["guard_dev"], curve[0]["guard_dev"], p["guard_dev"])
        if eligible(p["dev"]["hits"], best, loss):
            selected = p["round"]
            best = p["dev"]["hits"]
        if p["best"] != selected:
            raise ValueError("invalid selection")
    if live["selected"] != selected or restarts[1]["source"] != selected:
        raise ValueError("round")
    if any(p[k] != ends["A"][k] for k in tests[:2] for p in runs["frozen"]["curve"]):
        raise ValueError("baseline")

    def scores(e):
        return {
            k: {
                "hits": e[k]["hits"],
                "new_errors": lost(data[k], ends["A"][k], e[k]),
                "fixed": lost(data[k], e[k], ends["A"][k]),
                "paired": e[k]["paired"],
                "group": e[k]["group"],
            }
            for k in tests
        }

    compact = [
        {
            "t": p["round"],
            "new": p["transfer"]["hits"],
            "old": p["guard"]["hits"],
            "group": p["transfer"]["group"],
            "loss": p["loss"],
            "saved": p["best"],
            "peak": p["memory"]["peak_physical"],
            "tps": p["speed"]["tps"],
            "text": p["speed"]["text"],
            "n": p["speed"]["tokens"],
        }
        for p in curve
    ]
    outcomes = {name: scores(ends[name]) for name in "ABC"}
    examples = {
        k: [
            dict(**row, pred=[ends[n][k]["pred"][i] for n in "ABC"])
            for i, row in enumerate(data[k])
        ]
        for k in tests
    }
    controls = {
        k: {
            "transfer": [p["transfer"]["hits"] for p in r["curve"]],
            "chosen": r["selected"],
            "final": r["final"]["hits"],
            "retained": r["retained"]["hits"],
        }
        for k, r in runs.items()
    }
    c = outcomes["C"]
    durable = (
        c["transfer"]["hits"] > outcomes["A"]["transfer"]["hits"]
        and c["final"]["hits"] > outcomes["A"]["final"]["hits"]
        and c["guard"]["new_errors"] <= 2
    )
    growth = (
        all(a["new"] <= b["new"] for a, b in pairwise(compact))
        and compact[-1]["new"] > compact[0]["new"]
    )
    return {
        "names": NAMES,
        "curve": compact,
        "selected": selected,
        "arms": outcomes,
        "examples": examples,
        "controls": controls,
        "bytes": (ROOT / "consolidated.npz").stat().st_size,
        "restarts": [r["pid"] for r in restarts],
        "growth": growth,
        "durable": durable,
        "peak": live["memory"]["peak_physical"],
    }


if __name__ == "__main__":
    r = summary()
    print(r["arms"], r["controls"], r["durable"])
    save(ROOT / "report.json", r)
