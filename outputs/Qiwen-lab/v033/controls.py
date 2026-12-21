"""Same arena, same probability learner, only the two policy switches change."""

from pathlib import Path
import json, sys
from audit33 import load, sha, verify, metrics, check, load_tokenizer, MODEL, tasks


def controls(out):
    tok = load_tokenizer(MODEL)
    ref = load("../v032/run01/ref.json")["runs"]
    base = load(out / "ref.json")
    initial = load(out / "allocation.json")["8"]["counts"]
    rows = {}
    raw = {}
    for mode in ["locked", "fixed", "reward"]:
        d = raw[mode] = load(out / (mode + ".json"))
        check(d["mode"] == mode and d["suite"] == "trial", "switch")
        for k in (
            "device",
            "chunk",
            "revision",
            "versions",
            "backend",
            "allocation",
            "policy",
            "os",
        ):
            check(d[k] == base[k], k)
        check(d["library"] == load(out / "live1.json")["library"], "binary")
        for name, h in d["source"].items():
            check(sha(name) == h, name)
        row = verify(d, ref, list(tasks(tok, "trial")), tok, initial)
        rows[mode] = dict(**row, aggregate=metrics(d["runs"]))
        print(mode, row["valid"], round(rows[mode]["aggregate"]["tps"], 2))
    for a, b in zip(raw["locked"]["runs"], raw["fixed"]["runs"], strict=True):
        check(a["learning"]["sha"] == b["learning"]["sha"], "probability drift")
        for phase in ("prefill", "decode"):
            check(a[phase]["misses"] == b[phase]["misses"], "LRU drift")
    check(all(r["valid"] for r in rows.values()), "control guards")
    (out / "controls.json").write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    controls(Path(sys.argv[1]))
