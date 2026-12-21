"""Compute the effect of changing one course, pairing against a same-step no-change control."""

from pathlib import Path
from statistics import mean

from common_night import get, sha


def count_pairs(hits):
    return sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))


def effect(panel, control, branch, course):
    gains = []
    losses = []
    for key, rows in panel.items():
        a, b = control[key]["pred"], branch[key]["pred"]
        target = [
            i for i, r in enumerate(rows) if r["group"] == course and key != "guard"
        ]
        others = [i for i, r in enumerate(rows) if i not in target and a[i] == r["y"]]
        assert others
        losses.append(100 * sum(b[i] != a[i] for i in others) / len(others))
        if not target:
            continue

        left = [a[i] != rows[i]["y"] for i in target]
        right = [b[i] != rows[i]["y"] for i in target]
        gains.extend(
            [
                sum(left),
                sum(right),
                sum(right) - sum(left),
                count_pairs(right) - count_pairs(left),
            ]
        )
    return [*gains, *losses]


def summarize():
    plan = get("drift_plan.json")
    note = "两种题序各从零开始。前 500 对共同学习，之后分别保持原习惯、或只反转一门课的标签，其余例题、次序和更新方法完全相同。每 100 对重启一个进程，续学只带 512 KiB 专家增量。每组测试 32 条新事实，同一事实用两种说法。"
    if not Path("drift_ref.json").exists():
        return [], [], note, "已排队，等待第一轮结果。"
    data = {**get("drift_panel.json"), "guard": get("../phase13/items.json")["guard"]}
    base = get("drift_ref.json")["results"]
    completed = {}
    tag = sha("drift_plan.json")
    for seed, key, j in plan["schedule"]:
        path = Path(f"drift-{seed}-{key}-{j:02}.json")
        if path.exists():
            item = get(path)
            assert item["plan"] == tag and item["restored"] == 24
            completed[seed, key, j] = item["results"]
    stable = []
    for j in range(11):
        group = (
            [v for (_, k, t), v in completed.items() if t == j and k == "same"]
            if j
            else [base]
        )
        if not group:
            continue
        lost = [
            100
            * sum(
                a == q["y"] and a != b
                for q, a, b in zip(
                    data["guard"],
                    base["guard"]["pred"],
                    v["guard"]["pred"],
                    strict=True,
                )
            )
            / base["guard"]["hits"]
            for v in group
        ]
        stable.append(
            [
                j * 100,
                len(group) if j else "—",
                *[f"{mean(v[key]['hits'] for v in group):.2f}" for key in data],
                f"{mean(lost):.2f}%",
            ]
        )
    changes = []
    result = f"已完成 {len(completed)}/{len(plan['schedule'])} 个百轮阶段。下表的保留组与反转组都按新偏好评分。每门课满分 8 道。整对差按换问法后两条事实同时答对计算。误伤率以同一时点保留组原先答对的其他课程及旧能力题为分母。"
    for j in range(6, 11):
        delta = [
            effect(data, completed[seed, "same", j], r, int(k[-1]))
            for (seed, k, t), r in completed.items()
            if k != "same" and t == j
        ]
        if not delta:
            continue
        values = [mean(a) for a in zip(*delta, strict=True)]
        _, _, c, _, d, e, f, p, u, v, w = values
        changes.append(
            [
                j * 100,
                len(delta),
                f"{c:+.2f}",
                f"{d:.2f}",
                f"{e:.2f}",
                f"{f:+.2f}",
                f"{p:+.2f}",
                f"{u:.2f}%",
                f"{v:.2f}%",
                f"{w:.2f}%",
            ]
        )
        if j == 10 and len(completed) == len(plan["schedule"]):
            ok = c > 0 and f > 0 and p > 0 and max(u, v, w) < 5
            result += (
                " 千轮终点"
                + ("达到" if ok else "未达到")
                + "定向改变和误伤率低于 5% 的联合目标。"
            )
    return stable, changes, note, result


def walkthrough():
    """Latest matched timestamp per course; keep every target fact, never rank by outcome."""
    data = get("drift_panel.json")
    plan = get("drift_plan.json")
    names = ["原件收藏", "清晨安排", "创作决策", "通知时机"]
    latest = {}
    for seed, branch, stage in plan["schedule"]:
        if branch == "same":
            continue
        path = Path(f"drift-{seed}-{branch}-{stage:02}.json")
        if path.exists():
            latest[seed, branch] = stage
    sets = []
    for (seed, branch), stage in latest.items():
        g = int(branch[-1])
        checkpoints = [
            get(f"drift-{seed}-{name}-{j:02}.json")
            for name, j in (("same", 5), ("same", stage), (branch, stage))
        ]
        assert all(item["plan"] == sha("drift_plan.json") for item in checkpoints)
        rows = []
        for i, r in enumerate(data["same"]):
            if r["group"] != g:
                continue
            cells = {}
            for key in data:
                assert data[key][i]["q"] == r["q"] and data[key][i]["y"] == r["y"]
                cells[key] = [item["results"][key]["scores"][i] for item in checkpoints]
            rows.append({"q": r["q"], "initial": r["y"], "scores": cells})
        sets.append(
            {
                "seed": seed,
                "course": names[g],
                "round": stage * 100,
                "questions": {
                    k: next(r["question"] for r in items if r["group"] == g)
                    for k, items in data.items()
                },
                "rows": rows,
            }
        )
    return sets
