"""Audit the additional GPU scheduling experiment separately from the main trial."""

from pathlib import Path
import sys, json
from audit32 import verify, check, sha, load
import bench32 as b


def audit(out, stem):
    d = load(out / (stem + ".json"))
    ref = load(out / "ref.json")
    control = load(out / "live1.json")
    for k in (
        "device",
        "versions",
        "allocation",
        "policy",
        "revision",
        "chunk",
        "backend",
        "mode",
        "suite",
    ):
        check(d[k] == control[k], k)
    for f, h in d["source"].items():
        check(sha(out / Path(f).name if f.endswith(".dylib") else f) == h, f)
    tok = b.load_tokenizer(b.MODEL)
    r = verify(d, ref["runs"], list(b.tasks(tok, "trial")), tok)
    r["same_state"] = all(
        t["learning"] == c["learning"]
        and t["decode"]["misses"] == c["decode"]["misses"]
        for t, c in zip(d["runs"], control["runs"], strict=True)
    )
    from audit32 import timing

    r["groups"] = {
        a: timing(ts)["tps"]
        for a, ts in [("new", d["runs"][:3]), ("long", d["runs"][3:])]
    }
    print(stem, {k: v for k, v in r.items() if k not in ["tasks", "learning"]})
    (out / (stem + "_audit.json")).write_text(json.dumps(r, indent=2))
    check(r["valid"] and r["same_state"], "supplemental trial failed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "overlap")
