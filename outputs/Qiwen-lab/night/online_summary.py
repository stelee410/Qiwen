"""Read finished runs only. Distinguish persistence, improvement and instruction direction."""

from pathlib import Path
from statistics import mean

from common_night import get, sha


def score(panel, guard, base, arm):
    hits = [r["y"] == pred for r, pred in zip(panel, arm["novel"]["pred"], strict=True)]
    direct = sum(ok and not r["reverse"] for r, ok in zip(panel, hits, strict=True))
    complete = sum(all(hits[i : i + 4]) for i in range(0, len(panel), 4))
    dropped = sum(
        b == r["y"] and b != a
        for r, b, a in zip(
            guard, base["guard"]["pred"], arm["guard"]["pred"], strict=True
        )
    )
    return [
        direct,
        sum(hits) - direct,
        sum(hits),
        complete,
        arm["guard"]["hits"],
        100 * dropped / base["guard"]["hits"],
    ]


def summary():
    plan = get("online_plan.json")
    panel = get("online_panel.json")
    guard = get("../phase13/items.json")["guard"]
    assert sha("online_panel.json") == plan["new"]
    cases = []
    observations = []
    for seed in plan["seeds"]:
        path = Path(f"onlinecheck-{seed}.json")
        if not path.exists():
            continue
        control = get(path)
        first, second = [get(f"online-{seed}-{j}.json") for j in (0, 1)]
        assert len({v["pid"] for v in (first, second, control)}) == 3
        assert all(
            v["plan"] == sha("online_plan.json") for v in (first, second, control)
        )
        assert sha(path.with_suffix(".npz")) == control["sha"]
        cases.append(control["results"])
        restored = first["scores"] == second["restored"]
        factory = first["factory"] == second["factory"]
        change = sum(
            (a[1] > a[0]) != (b[1] > b[0])
            for a, b in zip(first["factory"], first["scores"], strict=True)
        )
        equal = (
            control["exact"]
            and control["same_steps"]
            and control["results"]["resumed"] == control["results"]["continuous"]
        )
        observations.append(
            (
                factory,
                restored,
                equal,
                change,
                max(first["memory"]["peak_physical"], second["memory"]["peak_physical"])
                / 2**30,
            )
        )
    note = "35B 每次只用一对事实更新本轮激活的末层专家。学完 32 对后重启，只恢复 512 KiB 增量，再学 32 对。第三进程从头连续学习相同内容。整批对照使用同一批 64 对。正反混教将一半问题换成相反问法，并相应改变标签。新编 16 组，每组两条事实、两种问法。旧能力沿用 48 道原题。"
    if not cases:
        return [], note, "已排队，等待首组完整复验。"
    count = len(cases)
    reset, restored, equal, change, peaks = zip(*observations, strict=True)
    verify = f"{count} 组中，重启后未加载增量时有 {sum(reset)} 组复现出厂分数。前半程平均改变了 {mean(change):.2f}/32 道题的判断。加载增量后 {sum(restored)} 组复现重启前全部 32 道题的原始分数，{sum(equal)} 组在续学和不中断学习时每步一致、终点权重和测试分数相同。两段在线学习进程的最高物理峰值为 {max(peaks):.2f} GiB。"
    table = []
    results = {}
    for key, name in [
        ("base", "出厂"),
        ("batch", "整批正问"),
        ("mixed_batch", "整批正反混教"),
        ("direct", "逐对正问"),
        ("half", "逐对混教前半程"),
        ("resumed", "逐对混教重启续学"),
        ("continuous", "逐对混教不中断"),
    ]:
        values = [score(panel, guard, r["base"], r[key]) for r in cases]
        avg = [mean(col) for col in zip(*values, strict=True)]
        results[key] = avg
        table.append(
            [
                name,
                32 if key == "half" else (0 if key == "base" else 64),
                *[f"{v:.2f}" + ("%" if j == 5 else "") for j, v in enumerate(avg)],
            ]
        )
    if count == len(plan["seeds"]):
        v, b, d = results["resumed"], results["base"], results["direct"]
        ok = (
            all(reset)
            and all(restored)
            and all(equal)
            and v[0] >= b[0]
            and v[1] >= b[1]
            and v[2] > max(b[2], d[2])
            and v[3] > max(b[3], d[3])
            and v[5] < 5
        )
        verify += (
            " 正反混教"
            + ("达到" if ok else "未达到")
            + "预设的迁移、保留和恢复联合目标。"
        )
    return table, note, verify
