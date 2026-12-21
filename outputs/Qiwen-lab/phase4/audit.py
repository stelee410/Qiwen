"""Offline audit. No new inference. Preserve the raw output and show a clock-copy ablation."""

from collections import Counter
from pathlib import Path
import json
from pipeline import additional, verdict
from samples import unseen
from study import clocks, grounded, route


def analyze(source):
    results = {}
    for key, cases in [("replay", unseen()), ("extra", additional())]:
        rows = source[key]["results"]
        assert [row["expected"] for row in rows] == cases
        out = Counter()
        for row in rows:
            t, r = row["expected"], row["actual"]
            q = t["q"]
            assert r["q"] == q and ("names" in r) == (route(q) == "preview")
            state = verdict(t, r)
            assert state == row["verdict"]
            out[state] += 1
            times = clocks(q)
            # Counterfactual name choice for an already known intent and explicit rule.
            out["pattern"] += ("add_event" if times else "add_task") == t["want"]
            args = r.get("args", {})
            # Copy only one clock span. Never change a tool, action, or date.
            if (
                state == "wrong_args"
                and len(times) == 1
                and set(args) == {"time", "action", "day"}
            ):
                candidate = dict(args, time=times[0])
                if (
                    grounded(q, candidate)
                    and verdict(t, dict(r, args=candidate, status="仅预览")) == "exact"
                ):
                    out["clock_only"] += 1
        assert all(out[k] == v for k, v in source[key]["summary"].items())
        results[key] = dict(total=len(cases), **out)
    prior = json.loads(Path("prior_filter.json").read_text())["decisions"]
    assert [row["q"] for row in prior] == [t["q"] for t in unseen()]
    results["prior"] = sum(row["decision"] == "preview" for row in prior)
    return results


if __name__ == "__main__":
    results = analyze(json.loads(Path("pipeline.json").read_text()))
    print(results)
    Path("audit.json").write_text(json.dumps(results, indent=2))
