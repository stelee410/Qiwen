"""Longer A/B trial. Compare complete generated token sequences."""

import json
import sys
from pathlib import Path

from report import agg, read


def main():
    full = "--all" in sys.argv
    compact = full or "--compact" in sys.argv
    root = Path("compact" if compact else "sustained")
    ref = read(root / "resident.json")["runs"]
    rows = []
    cases = (
        ("resident", "paged4", "paged6")
        if compact
        else ("resident", "sync", "paged8", "paged12", "paged16")
    )
    if full:
        cases += ("paged8", "paged12", "paged16", "sync")
    for case in cases:
        path = root / (case + ".json")
        record = read(path)
        answers = record["runs"]
        matches = [
            a["question"] == b["question"] and a["ids"] == b["ids"]
            for a, b in zip(answers, ref, strict=True)
        ]
        timings = [ms for a in answers for ms in a["latency_ms"][95:]]
        row = {
            "name": case,
            "peak_gib": record["peak_gib"],
            "within_target": record["within_target"],
            "matches": matches,
            "load_s": record["load_s"],
            "tps_after_first_96": 1000 * len(timings) / sum(timings),
            **agg(answers),
        }
        print(row)
        rows.append(row)
    (root / ("all.json" if full else "summary.json")).write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    if any(not all(r["matches"]) or r["within_target"] is False for r in rows):
        raise SystemExit("check token parity / budget")


if __name__ == "__main__":
    main()
