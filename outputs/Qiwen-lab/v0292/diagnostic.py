from io292 import read, write


def calculate():
    summary = {}
    for g, d in read("additional/details.json").items():
        summary[g] = {}
        for arm in ("before", "active"):
            xs = [
                (t[arm][-1]["estimate"] == k["goal"], min(t[arm][-1]["confidence"]))
                for k, t in zip(d["keys"], d["trace"], strict=True)
            ]
            summary[g][arm] = dict(
                top_pair_correct=sum(a for a, b in xs),
                correct_below_threshold=sum(a and b < 0.5 for a, b in xs),
                wrong_above_threshold=sum(not a and b >= 0.5 for a, b in xs),
            )
        summary[g]["regressions"] = [
            r
            for r in d["rows"]
            if r["out"]["before"] == (r["i"] if r["kind"] == "true" else None)
            and r["out"]["active"] != r["out"]["before"]
        ]
    return summary


if __name__ == "__main__":
    write("diagnostic.json", calculate())
