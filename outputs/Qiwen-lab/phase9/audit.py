import json

import numpy as np
from native7 import TOKENS

from hierarchy import TOOLS
from syllabus import HERE, syllabus


def summarize():
    data = json.loads((HERE / "results.json").read_text())
    c = data["controls"]
    idx = [i for i, r in enumerate(syllabus()) if r["split"] in ("fresh", "distractor")]
    rows = syllabus()
    out = {}
    for k, rec in c.items():
        out[k] = {g: v["hits"] for g, v in rec.items()}
        out[k]["unseen"] = sum(out[k][g] for g in ("fresh", "distractor"))
    baseline = c["start"]
    final = c["hierarchy"]

    def answers(record):
        return np.array(record["fresh"]["ok"] + record["distractor"]["ok"])

    before, after = answers(baseline), answers(final)
    reversed_pairs = (
        c["reverse"]["fresh"]["pairs"] + c["reverse"]["distractor"]["pairs"]
    )
    reverse = sum(
        p == [TOKENS[1 - TOOLS.index(rows[i]["want"])]] * 2
        for i, p in zip(idx, reversed_pairs, strict=True)
    )
    stats = []
    for group in zip(*(z["rounds"] for z in data["courses"]), strict=True):
        counts = [r["scores"]["fresh"] + r["scores"]["distractor"] for r in group]
        stats.append(
            {
                "n": group[0]["count"],
                "unseen": counts,
                "mean": float(np.mean(counts)),
                "interaction": sum(r["rule"]["kind"] == "interaction" for r in group),
            }
        )
    summary = {
        "scores": out,
        "gains": int((after & ~before).sum()),
        "losses": int((before & ~after).sum()),
        "reverse_target": reverse,
        "diagnostics": data["diagnostic"],
        "rounds": stats,
    }
    print(summary)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize()
