"""Compare original receipts, local retrieval, exact joining and a clean teaching control."""

from environment import Design, read, write
from run import Assessment
from sleep import SEEDS, ETA, lesson, quiz


def revision(d, records, key):
    examples = d.review.copy()
    assert len(records) >= len(examples)
    for i, row in enumerate(records[: len(examples)]):
        assert row["ticket"] == d.study[i]["ticket"]
        received = row[key] if row[key] is not None else row["original"]
        examples[i, 1] = d.model["codes"].tolist().index(received)
    return examples


def audit():
    d = Design()
    scorer = Assessment(d)
    data = read("ledger/retrieved.json")["rows"]
    first = revision(d, data, "original")
    scores = {}
    for key in ["original", "sag", "exact", "clean"]:
        review = d.review if key == "clean" else revision(d, data, key)
        observed = d.review if key == "clean" else first
        changed = []
        results = []
        for seed in SEEDS:
            ws, _ = lesson(d, "sleep", seed, ETA, first=observed, reviews=review)
            r = {k: quiz(d, ws[k]) for k in ["first", "ready", "40"]}
            rep, _ = scorer.apply(ws["40"])
            r["passed"] = sum(s["passed"] for s in rep.values())
            results.append(r)
        scores[key] = dict(
            repaired=int((observed[:, 1] != review[:, 1]).sum()),
            changed={
                k: sum(r[k]["changed"] for r in results)
                for k in ["first", "ready", "40"]
            },
            after=sum(r["passed"] == 26 for r in results),
            same=sum(r["40"]["same"] for r in results),
            old=sum(r["40"]["old"] for r in results),
        )
    return scores


if __name__ == "__main__":
    r = audit()
    write("ledger/education.json", r)
    print(r)
