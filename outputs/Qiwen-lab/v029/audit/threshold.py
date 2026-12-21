"""Post-hoc ceiling for one cutoff, retaining all candidate choices."""

from learn import infer
from measure import read, write


def ceiling():
    rows = read("audit/results/rows.json")
    unit = read("learned/units.json")["joint"]

    def point(row):
        a = row["trace"].get("joint")
        return infer(unit, a["features"]) if a else -1

    positives = [row for row in rows if row["kind"] == "true"]
    negatives = [row for row in rows if row["kind"] == "reverse"]
    assert len(positives) == len(negatives) == 24
    assert all(
        r["trace"]["joint"]["event"] == r["episode"]
        for r in negatives
        if r["pred"]["joint"] is not None
    )
    boundaries = {0.0, 1.0, 0.5} | {
        point(r) for r in positives + negatives if point(r) >= 0
    }
    scores = [
        (
            sum(
                point(r) >= cut and r["trace"]["joint"]["event"] == r["gold"]
                for r in positives
            ),
            sum(point(r) >= cut for r in negatives),
        )
        for cut in boundaries
    ]
    return dict(
        max_hits_at_most_one_false=max(p for p, n in scores if n <= 1),
        min_false_at_least_twenty_hits=min(n for p, n in scores if p >= 20),
        true_no_candidate=sum("joint" not in p["trace"] for p in positives),
        reverse_false_correct_topic=sum(
            n["pred"]["joint"] == n["episode"] for n in negatives
        ),
    )


if __name__ == "__main__":
    result = ceiling()
    write("audit/threshold.json", result)
    print(result)
