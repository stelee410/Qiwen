"""Pair each changed endpoint to an independently treated unchanged endpoint."""

from pathlib import Path
from statistics import mean

from common_night import get, sha
from drift_summary import count_pairs


def aligned(data, base, control, changed, course):
    gains = []
    pair_gains = []
    losses = []
    for key in ("same", "paraphrase", "novel", "guard", "retention"):
        rows = data[key]
        guard = key in ("guard", "retention")
        a = (base if guard else control)[key]["pred"]
        b = changed[key]["pred"]
        target = [i for i, r in enumerate(rows) if not guard and r["group"] == course]
        if target:
            before = [a[i] != rows[i]["y"] for i in target]
            after = [b[i] != rows[i]["y"] for i in target]
            gains.append(sum(after) - sum(before))
            if key != "same":
                pair_gains.append(count_pairs(after) - count_pairs(before))
        old = [i for i, r in enumerate(rows) if i not in target and a[i] == r["y"]]
        assert old
        losses.append(100 * sum(a[i] != b[i] for i in old) / len(old))
    return [*gains, *pair_gains, *losses]


def summarize():
    plan = get("consolidate_plan.json")
    cases = []
    for seed in plan["seeds"]:
        file = Path(f"consolidate-{seed}.json")
        if not file.exists():
            continue
        item = get(file)
        assert item["plan"] == sha("consolidate_plan.json") and item["rollback"]
        cases.append(item)
    note = "探索性复核。千轮终点用 32 道无标签旧验证题的末层输入，去掉与其重叠的权重增量。等幅对照沿原方向缩小到同样的增量范数。每条路径单独处理，不给出哪门课改变。保留组也做相同处理。两种换问法分别使用本轮的 32 条事实和此前补充题的另 32 条事实。目标分差与整对差相对同法保留组，满分分别为 8 道和 4 对。其他课误伤取三组题各自平均误伤率的最大值。两套旧能力丢题率相对出厂计算。重复使用既有题组，只能作探索性判断。"
    if not cases:
        return [], note + " 正等待一套题序的五条路径全部完成。"
    data = {
        **get("drift_panel.json"),
        "guard": get("../phase13/items.json")["guard"],
        **get("fresh.json"),
    }
    rows = []
    for k, label in [
        ("raw", "原始续学"),
        ("matched", "等幅缩小"),
        ("projected", "投影保护"),
    ]:
        values = []
        for case in cases:
            results = case["results"]
            for g in range(4):
                values.append(
                    aligned(
                        data,
                        case["factory"],
                        results["same"][k],
                        results[f"flip{g}"][k],
                        g,
                    )
                )
        avg = [mean(c) for c in zip(*values, strict=True)]
        ok = min(avg[:5]) > 0 and max(avg[5:]) < 5
        rows.append(
            [
                label,
                len(values),
                *[f"{x:+.2f}" for x in avg[:5]],
                *[f"{x:.2f}%" for x in (max(avg[5:8]), *avg[8:])],
                ("达到" if ok else "未达") if len(values) == 8 else "待齐",
            ]
        )
    return rows, note + " 要求五项分差均为正，三项损失均低于 5%。"
