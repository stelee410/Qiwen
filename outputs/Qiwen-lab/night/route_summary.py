"""Paired comparisons of the offline switch. No choice of method or checkpoints by test score."""

from pathlib import Path
from statistics import mean

from common_night import get, sha
from drift_summary import count_pairs


def effect(data, base, before, after, g):
    target = []
    damage = []
    for key in ("same", "other", "near", "guard"):
        rows = data[key]
        a, b = before[key]["pred"], after[key]["pred"]
        ids = [
            i
            for i, r in enumerate(rows)
            if key in ("same", "other") and r["group"] == g
        ]
        if ids:
            old = [a[i] != rows[i]["y"] for i in ids]
            new = [b[i] != rows[i]["y"] for i in ids]
            target.extend(
                [sum(new), sum(new) - sum(old), count_pairs(new) - count_pairs(old)]
            )
        others = [i for i, r in enumerate(rows) if i not in ids and a[i] == r["y"]]
        assert others
        damage.append(100 * sum(b[i] != a[i] for i in others) / len(others))
    factory = base["guard"]
    dropped = sum(
        x == row["y"] and x != y
        for row, x, y in zip(
            data["guard"], factory["pred"], after["guard"]["pred"], strict=True
        )
    )
    return [*target, *damage, 100 * dropped / factory["hits"]]


def summarize():
    plan = get("route_plan.json")
    cases = []
    for seed in plan["seeds"]:
        p = Path(f"route-{seed}.json")
        if p.exists():
            record = get(p)
            assert record["plan"] == sha("route_plan.json") and record["rollback"]
            cases.append(record)
    note = "用独立编写的 32 条事实、16 道用词相近的干扰题和原 48 道旧能力题复核。第 500 轮为固定保存点。单题错误提示触发后，仅在模型判定属于该课时使用第 1,000 轮增量，否则沿用保存点。错位对照把提示移至下一门课。每种方法都和自身偏好未变的路径比较。每门课 8 道、4 对。最坏误伤取同问法、换问法、干扰题和旧能力题四项平均丢题率的最大值。末列单独以出厂为基线。"
    if not cases:
        return [], note + " 等待首套题序完成。"
    data = {**get("route_cases.json"), "guard": get("../phase13/items.json")["guard"]}
    accuracy = []
    for k, rows in data.items():
        correct = sum(
            c == (r["group"] if k in ("same", "other") else 4)
            for case in cases
            for c, r in zip(case["routes"][k], rows, strict=True)
        )
        accuracy.append(f"{correct}/{len(rows) * len(cases)}")
    note += (
        " 用前 64 对例题和 32 道旧验证题的冻结隐向量分五类，教学时提供课程名，测试时只看隐向量。四组题的分类命中依次为"
        + "、".join(accuracy)
        + f"。两份增量共 1 MiB，分类向量另占 {cases[0]['prototype_bytes'] / 1024:g} KiB。本表为离线逐题选择实测分数。单次前向切换另见下方复验。"
    )
    table = []
    stats = {}
    for method, label in (
        ("keep", "仅保存点"),
        ("all", "全用新权重"),
        ("rotate", "错位对照"),
        ("detected", "按提示选用"),
    ):
        values = []
        for rec in cases:
            branches = rec["results"]
            anchor = branches["same"]["arms"][method]
            for g in range(4):
                values.append(
                    effect(
                        data,
                        rec["factory"],
                        anchor,
                        branches[f"flip{g}"]["arms"][method],
                        g,
                    )
                )
        v = [mean(c) for c in zip(*values, strict=True)]
        stats[method] = v
        table.append(
            [
                label,
                len(values),
                f"{v[0]:.2f}",
                f"{v[1]:+.2f}",
                f"{v[2]:+.2f}",
                f"{v[3]:.2f}",
                f"{v[4]:+.2f}",
                f"{v[5]:+.2f}",
                f"{max(v[6:10]):.2f}%",
                f"{v[10]:.2f}%",
            ]
        )
    if len(cases) == 2:
        v = stats["detected"]
        ok = (
            min(v[i] for i in (1, 2, 4, 5)) > 0
            and v[4] > stats["rotate"][4]
            and max(v[6:10]) < 5
        )
        note += (
            " 按提示选用"
            + ("达到" if ok else "未达到")
            + "预设目标。两种问法的分差和整对差都须为正，换问法分差须超过错位对照，最坏误伤须低于 5%。"
        )
    return table, note
