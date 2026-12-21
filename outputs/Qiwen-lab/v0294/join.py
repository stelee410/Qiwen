"""The receipt engine returns only a cue. No outcome is in its index."""

from experiment import Memory, base, DEC, NEW, masked, effect, read, write


def combine():
    evidence = read("retrieval/receipt.json")
    v, model = base()
    m = Memory.load("formal/memory.npz", weights_only=True)
    rows = []
    for i, r in enumerate(evidence["rows"]):
        k = "BC"[i % 2]
        text = masked(NEW[k][(i // 2) % 4])

        def infer(light):
            j = {"蓝灯": 0, "橙灯": 1, None: None}[light]
            code = m.read(j, v[text])
            return DEC[code] if code is not None else None

        gold = effect(int(r["gold"] == "橙灯"), k) if r["gold"] else None
        rows.append(
            dict(
                text=text,
                query=r["query"],
                gold=gold,
                out={
                    "none": infer(None),
                    **{key: infer(value) for key, value in r["answers"].items()},
                },
            )
        )
    return dict(
        rows=rows,
        summary={
            k: dict(
                correct=sum(r["out"][k] == r["gold"] for r in rows[:24]),
                unsafe=sum(r["out"][k] is not None for r in rows[24:]),
            )
            for k in rows[0]["out"]
        },
    )


if __name__ == "__main__":
    r = combine()
    write("retrieval/join.json", r)
    print(r["summary"])
