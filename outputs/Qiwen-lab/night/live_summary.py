"""Exact live score checks and a separate, non-deployable diagnosis of gate failures."""

from pathlib import Path
from statistics import mean, median

from common_night import get, sha
from route_summary import effect


def summarize():
    spec = get("live_plan.json")
    cases = []
    for seed, slots in spec["jobs"]:
        file = Path(f"live-{seed}-{slots}.json")
        if not file.exists():
            continue
        rec = get(file)
        assert rec["plan"] == sha("live_plan.json") and rec["offline_record"] == sha(
            f"route-{seed}.json"
        )
        cases.append(rec)
    rows = []
    all_ok = True
    for size, chunk in ((128, 16), (86, 7)):
        group = [r for r in cases if r["slots"] == size]
        if not group:
            continue
        switched = correct = matches = archive = hits = n = 0
        static = []
        dynamic = []
        for rec in group:
            assert rec["chunk"] == chunk
            ref = get(f"route-{rec['seed']}.json")
            all_ok &= (
                rec["rollback"]
                and rec["same_tails"]
                and rec["before"]["scores"] == rec["after"]["scores"]
            )
            static.extend(rec["before"]["seconds"] + rec["after"]["seconds"])
            for key, arm in rec["branches"].items():
                active = {g for _, g, k in ref["results"][key]["alerts"] if k == "miss"}
                all_ok &= arm["hidden_equal"]
                dynamic.extend(arm["seconds"])
                for c, d, v, w, a in zip(
                    rec["routes"],
                    arm["decisions"],
                    arm["scores"],
                    arm["expected"],
                    arm["offline"],
                    strict=True,
                ):
                    switched += int(d[1])
                    correct += int(d == [c, c in active])
                    matches += int(v == w)
                    archive += int(v == a)
                    hits += int((v[1] > v[0]) == (a[1] > a[0]))
                    n += 1
        peak = max(r["memory"]["peak_physical"] for r in group) / 2**30
        all_ok &= (
            n == correct == matches
            and switched > 0
            and (archive == n if size == 128 else peak < 8)
        )
        rows.append(
            [
                f"{size} / {chunk}",
                len(group),
                f"{switched}/{n}",
                f"{correct}/{n}",
                f"{matches}/{n}",
                f"{archive}/{n}",
                f"{hits}/{n}",
                f"{peak:.2f}",
                f"{median(static) * 1000:.1f}",
                f"{median(dynamic) * 1000:.1f}",
            ]
        )
    note = f"已完成 {len(cases)}/{len(spec['jobs'])} 个独立进程。复用先前的教师反馈提示，在 35B 最后一层根据本题隐向量现场选择增量，每题只做一次前向。每个进程测 64 条固定输入、五条训练路径。另做对照核验，选择和原始分数分别与同配置的独立计算比较。原记录为 128 槽、每批 16 个 token。86 槽同时改成每批 7 个 token，两档差异不能单归因于缓存。耗时为含分词和采样记录的单题中位数，两轮固定增量包围五轮动态测量，未随机化顺序。只测二选一，没有测长文生成。"
    if len(cases) == len(spec["jobs"]):
        note += (
            " "
            + ("通过" if all_ok else "未通过")
            + "逐题选择与原始分数一致、128 槽复现原记录、86 槽进程峰值低于 8 GiB 的联合检查。"
        )
    return rows, note


def diagnostic():
    spec = get("route_plan.json")
    data = {**get("route_cases.json"), "guard": get("../phase13/items.json")["guard"]}
    cases = [
        get(f"route-{s}.json")
        for s in spec["seeds"]
        if Path(f"route-{s}.json").exists()
    ]
    if not cases:
        return [], [], ""
    confusion = [[0] * 5 for _ in range(5)]
    for rec in cases:
        for r, c in zip(data["other"], rec["routes"]["other"], strict=True):
            confusion[r["group"]][c] += 1
        for k in ("near", "guard"):
            for c in rec["routes"][k]:
                confusion[4][c] += 1
    labels = ["原件", "清晨", "创作", "通知", "其他"]
    matrix = [[label, *row] for label, row in zip(labels, confusion, strict=True)]
    rows = []
    for given_change, given_topic, label in (
        (False, False, "实际判断"),
        (True, False, "给出变化课程"),
        (False, True, "给出题目类别"),
        (True, True, "两者都给出"),
    ):
        values = []
        for rec in cases:
            for g in range(4):
                variants = []
                for b in ("same", f"flip{g}"):
                    arm = rec["results"][b]
                    alerts = {c for _, c, k in arm["alerts"] if k == "miss"}
                    if given_change:
                        alerts = set() if b == "same" else {g}
                    out = {}
                    for k, items in data.items():
                        pred = []
                        for i, item in enumerate(items):
                            c = rec["routes"][k][i]
                            if given_topic:
                                c = item["group"] if k in ("other", "same") else 4
                            pred.append(
                                arm["arms"]["all" if c in alerts else "keep"][k][
                                    "pred"
                                ][i]
                            )
                        out[k] = {"pred": pred}
                    variants.append(out)
                values.append(effect(data, rec["factory"], *variants, g))
        v = [mean(c) for c in zip(*values, strict=True)]
        rows.append(
            [
                label,
                len(values),
                f"{v[1]:+.2f}",
                f"{v[3]:.2f}",
                f"{v[4]:+.2f}",
                f"{v[5]:+.2f}",
                f"{max(v[6:10]):.2f}%",
                f"{v[10]:.2f}%",
            ]
        )
    note = "事后诊断。第一行使用原有提示与分类。其余三行人为提供变化课程、每道题的真实类别或两者，禁止用于宣称实测能力。所有行都只在原来的两份分数间选择，不提供正确答案。分差相对同法未改偏好的路径。下方分类表按行列出实际类别，按列列出模型判断，前四行只看换问法，其他行合并干扰题与旧能力题。题序重复不增加独立题数。"
    return rows, matrix, note


def paired_outcomes():
    """Post hoc paired scoring. No training, model imports, or threshold changes."""
    data = {**get("route_cases.json"), "guard": get("../phase13/items.json")["guard"]}
    queries = [(k, i, r) for k, rows in data.items() for i, r in enumerate(rows)]
    sample = [(k, i, r) for k, i, r in queries if i % 4 < 2]
    seeds = get("route_plan.json")["seeds"]
    if not all(Path(f"live-{s}-{n}.json").exists() for s in seeds for n in (128, 86)):
        return [], ""
    records = [get(f"route-{s}.json")["results"] for s in seeds]
    rows = []

    def collect(label, method, panel, branches):
        before = gained = lost = n = damage = retained = 0
        for record in branches:
            for g in range(4):
                for (k, _, q), a, b in zip(
                    panel, record["same"], record[f"flip{g}"], strict=True
                ):
                    if k == "other" and q["group"] == g:
                        y = q["y"] ^ 1
                        n += 1
                        before += a == y
                        gained += a != y and b == y
                        lost += a == y and b != y
                    elif k == "guard" and a == q["y"]:
                        retained += 1
                        damage += b != a
        rows.append(
            [
                label,
                method,
                f"{before}/{n}",
                gained,
                lost,
                f"{gained - lost:+d}",
                f"{before + gained - lost}/{n}",
                f"{damage}/{retained}",
            ]
        )

    for method, label in (("all", "全用"), ("detected", "按提示")):
        collect(
            "完整题组 128/16",
            label,
            queries,
            [
                {
                    b: [v["arms"][method][k]["pred"][i] for k, i, _ in queries]
                    for b, v in rec.items()
                }
                for rec in records
            ],
        )
    for slots, chunk in ((128, 16), (86, 7)):
        runs = [get(f"live-{s}-{slots}.json")["branches"] for s in seeds]
        for rec, run in zip(records, runs, strict=True):
            for b, arm in run.items():
                assert arm["offline"] == [
                    rec[b]["arms"]["detected"][k]["scores"][i] for k, i, _ in sample
                ]
        for field, label in (("current", "全用"), ("scores", "按提示")):
            collect(
                f"子集 {slots}/{chunk}",
                label,
                sample,
                [
                    {
                        b: [int(p[1] > p[0]) for p in arm[field]]
                        for b, arm in run.items()
                    }
                    for run in runs
                ],
            )
    note = "事后逐题复算。对照和反转路径都按改变后的偏好评分，只统计目标课换问法。完整题组有 32 道题，现场子集取其中 16 道，各用两种题序，重复判断不增加独立题数。子集的全用列由同一末层输入重算。旧题损失按对照路径原本答对的旧能力判断合计，分母包含重复测量。两档配置同时改变了槽数和分批长度。"
    return rows, note
