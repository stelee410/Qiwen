"""Post-hoc transfer and frozen-threshold diagnostics. No changes to original trials."""

from collections import Counter

from learn import features, infer
from measure import read, write


def report():
    units = read("learned/units.json")
    held = [x for x in read("first/rows.json") if x["split"] == "test"]

    def mean_vote(x):
        t = x["trace"]
        if t["familiar"] and t["ctx"] == x["observed"] and sum(t["margins"]) > 0:
            return t["slot"]

    def retro(x):
        t = x["paths"]["main"]
        if (
            "event" in t
            and infer(units["joint"], features(t["cos"], t["margins"])) >= 0.5
        ):
            return t["event"]

    def summarize(rows, fn):
        stats = {}
        for x in rows:
            y = fn(x)
            stats.setdefault(x["kind"], Counter())[
                "defer" if y is None else "hit" if y == x["gold"] else "error"
            ] += 1
        return stats

    return dict(
        first_mean=summarize(held, mean_vote),
        extra_learned=summarize(read("extra/rows.json"), retro),
        joint_differs_support=sum(
            x["pred"]["joint"] != x["pred"]["support"]
            for x in read("learned/rows.json")
        ),
    )


if __name__ == "__main__":
    write("posthoc.json", report())
