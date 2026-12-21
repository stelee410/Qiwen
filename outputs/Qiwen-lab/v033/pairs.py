"""Matched output positions only, no causal attribution or independent-window assumption."""


def compare(raw):
    result = []
    for j in (0, 1):
        deltas = []
        for i in (1, 2):
            old = raw["old" + str(i)]["runs"][j]
            live = raw["live" + str(i)]["runs"][j]
            if old["ids"] != live["ids"]:
                return []
            a, b = old["latency"], live["latency"]
            deltas.append(
                [
                    1000 * (sum(a[k : k + 64]) - sum(b[k : k + 64])) / 64
                    for k in range(0, len(a) - 63, 64)
                ]
            )
        pairs = list(zip(*deltas, strict=True))
        result.append(
            dict(
                name=old["name"],
                blocks=len(pairs),
                both_faster=sum(min(p) > 0 for p in pairs),
                both_slower=sum(max(p) < 0 for p in pairs),
                saved_ms_per_step=deltas,
            )
        )
    return result
