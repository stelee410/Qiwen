"""Summarize only complete pairs on pre-registered complementary questions."""

from pathlib import Path
from statistics import mean

from common_night import get, sha


def stats(data, base, arm):
    def hits(group, variant):
        return [
            q["y"] == v
            for q, v in zip(data[group], variant[group]["pred"], strict=True)
        ]

    def loss(group):
        pre = hits(group, base)
        post = hits(group, arm)
        return 100 * sum(a and not b for a, b in zip(pre, post, strict=True)) / sum(pre)

    ok = hits("novel", arm)
    direct = sum(o for o, q in zip(ok, data["novel"], strict=True) if not q["reverse"])
    cases = sum(all(ok[i : i + 4]) for i in range(0, 64, 4))
    return (
        direct,
        sum(ok) - direct,
        sum(ok),
        cases,
        sum(hits("retention", arm)),
        loss("retention"),
        sum(hits("blind", arm)),
        loss("guard"),
    )


def passes(a, b):
    return a[0] >= b[0] and a[1] >= b[1] and a[2] > b[2] and a[3] > b[3] and a[5] < 5


def summarize():
    plan = get("polarity_plan.json")
    data = {
        **get("polarity.json"),
        "blind": get("blind.json"),
        "guard": get("../phase13/items.json")["guard"],
    }
    assert sha("polarity.json") == plan["sha"]
    allruns = []
    for seed in plan["seeds"]:
        p = Path(f"cross35-{seed}.json")
        if not p.exists():
            continue
        large = get(p)
        path = f"cross4-{seed}.json"
        small = get(path)
        assert large["four"] == sha(path) and large["sha"] == sha(p.with_suffix(".npz"))
        assert (
            small["panel"] == large["panel"] == plan["sha"]
            and small["rollback"]
            and large["rollback"]
        )
        allruns.append({"4B": small["results"], "35B": large["results"]})
    note = "每组含两种相反事实。对每条事实再用正反问法各问一次。四次都对才计入整组。只有两种问法的平均分都不降、总分与整组数均提高、原对现错率低于 5%，才算达标。“原留出”和“原旧题丢失率”复查最初的留出题和旧题，不参与达标判定。相同题目重复抽样不增加独立题数。"
    names = {
        "base": "出厂",
        "regular": "常规",
        "protected": "保护",
        "eight": "保护八专家",
    }
    table = []
    if not allruns:
        return table, note
    for size, variants in plan["arms"].items():
        for name in variants:
            v = [stats(data, r[size]["base"], r[size][name]) for r in allruns]
            avg = [mean(column) for column in zip(*v, strict=True)]
            if name == "base":
                baseline = avg
                result = "参照"
            elif len(allruns) < len(plan["seeds"]):
                result = "进行中"
            else:
                result = "达到" if passes(avg, baseline) else "未达"
            table.append(
                [
                    f"{size} {names[name]}",
                    len(allruns),
                    *[
                        f"{x:.2f}" + ("%" if i in (5, 7) else "")
                        for i, x in enumerate(avg)
                    ],
                    result,
                ]
            )
    return table, note


def split_accuracy(panel, pred):
    truth = [q["y"] for q in panel]
    assert sum(truth) * 2 == len(panel) == len(pred)
    by_label = [
        100
        * sum(y == v == key for y, v in zip(truth, pred, strict=True))
        / truth.count(key)
        for key in (1, 0)
    ]
    pairs = [(a, b) for a, b in zip(pred[::2], pred[1::2], strict=True)]
    assert all(a + b == 1 for a, b in zip(truth[::2], truth[1::2], strict=True))
    correct = sum(
        (x, y) == (a, b)
        for (x, y), a, b in zip(pairs, truth[::2], truth[1::2], strict=True)
    )
    inverted = sum(
        (x, y) == (b, a)
        for (x, y), a, b in zip(pairs, truth[::2], truth[1::2], strict=True)
    )
    tied = sum(a == b for a, b in pairs)
    assert correct + tied + inverted == len(pairs)
    return [*by_label, 100 * sum(pred) / len(pred), correct, tied, inverted]


def response_shift(paired):
    rows = []

    def append(name, panel, preds):
        vals = [split_accuracy(panel, pred) for pred in preds]
        if not vals:
            return
        cols = [
            f"{mean(v):.2f}" + ("%" if i < 3 else "")
            for i, v in enumerate(zip(*vals, strict=True))
        ]
        rows.append([name, len(vals), len(panel) // 2, *cols])

    for i, model in enumerate(("4B 出厂", "4B 常规", "35B 出厂", "35B 常规")):
        append(
            "首次 · " + model,
            get("blind.json"),
            [p[i]["blind"]["pred"] for p in paired],
        )
    trials = [get(p) for p in sorted(Path().glob("preserve-*.json"))]
    for k, name in [("base", "出厂"), ("regular", "常规"), ("protected", "保护")]:
        append(
            "补充 · 4B " + name,
            get("fresh.json")["novel"],
            [v["small"][k]["novel"]["pred"] for v in trials],
        )
    note = "两套偏好题均有一半正确答案为“是”。同一情境下，一条事实应该回答“是”，另一条应该回答“否”。两次回答相同说明没有区分这两个事实。整对全对、同答、整对答反三项合计为题对数。回答“是”的比例变化可以提示倾向，但不能单独证明迁移。"
    return rows, note
