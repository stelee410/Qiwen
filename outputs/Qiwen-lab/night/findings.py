"""Additional prespecified summaries. Keep numeric controls apart from learning effects."""

from pathlib import Path
from statistics import mean

from common_night import get, sha


def paging(extra):
    if not extra:
        return [], "等待分槽复测。"
    reference = get("main-31-10.json")
    baseline = get("extra-31.json")
    forced = {v["kind"]: v["logits"] for v in baseline["measurements"]}
    matches = {}
    if Path("prefill.json").exists():
        test = get("prefill.json")
        assert test["digest"] == reference["sha"]
        matches = test["comparisons"]
    summary = []
    for slots in sorted({r["slots"] for r in extra}):
        chunk = min(16, slots // 8)
        panel = [r for r in extra if r["slots"] == slots]

        def measure(r, chunk=chunk):
            assert r["sha"] == reference["sha"] and r["tokens"] == baseline["tokens"]
            original = 0
            pred = 0
            length = 0
            for k, data in r["scores"].items():
                pred += sum(
                    (x[1] > x[0]) == (y[1] > y[0])
                    for x, y in zip(
                        data, reference["retained"][k]["scores"], strict=True
                    )
                )
                original += sum(
                    x == y
                    for x, y in zip(
                        data, reference["retained"][k]["scores"], strict=True
                    )
                )
                if str(chunk) in matches:
                    length += sum(
                        x == y
                        for x, y in zip(
                            data, matches[str(chunk)]["scores"][k], strict=True
                        )
                    )
            assert original == r["match"]
            return [
                original,
                pred,
                length if str(chunk) in matches else None,
                int(all(v["logits"] == forced[v["kind"]] for v in r["measurements"])),
            ]

        stats = [measure(r) for r in panel]

        def display(pos, stats=stats):
            a = [x[pos] for x in stats]
            if a[0] is None:
                return "待测"
            return str(a[0]) if min(a) == max(a) else f"{min(a)}–{max(a)}"

        summary.append(
            [
                slots,
                chunk,
                display(0),
                display(1),
                display(2),
                f"{sum(z[3] for z in stats)}/{len(stats)}",
            ]
        )
    message = "默认预填充每批读入的 token 数随槽数变化。比较基准固定为 128 槽、每批 16 个 token。末列单独检查相同的逐 token 输入下，出厂与巩固状态各自的原始分数是否都与对应基准一致。"
    if matches:
        ok = all(row[4] == "112" for row in summary)
        message += (
            " 固定每批长度后，各容量都逐项复现相同长度下 128 槽的分数。原先的差异可由预填充分批方式解释。"
            if ok
            else " 固定分批长度仍有差异，需要继续排查。"
        )
    return summary, message


def preserve():
    files = sorted(Path().glob("preserve-*.json"))
    if not files:
        return [], "等待补充实验。"
    d = get("fresh.json")
    digest = sha("fresh.json")
    assert digest == get("protection.json")["sha"]
    experiments = []
    for p in files:
        r = get(p)
        if (
            r["sha"] != digest
            or sha(p.with_suffix(".gguf")) != r["meta"]["digest"]
            or not r["rollback"]
        ):
            raise ValueError(str(p))
        experiments.append(r)
    table = []
    for model, title in [("small", "4B"), ("big", "35B")]:
        for arm, label in [
            ("base", "出厂"),
            ("regular", "常规更新"),
            ("protected", "保护旧题方向"),
        ]:
            if arm == "protected" and model == "big":
                continue
            stats = []
            for r in experiments:
                before = r[model]["base"]
                after = r[model][arm]
                for group, panel in d.items():
                    assert after[group]["hits"] == sum(
                        row["y"] == pred
                        for row, pred in zip(panel, after[group]["pred"], strict=True)
                    )
                lost = sum(
                    prev == row["y"] and now != prev
                    for prev, now, row in zip(
                        before["retention"]["pred"],
                        after["retention"]["pred"],
                        d["retention"],
                        strict=True,
                    )
                )
                stats.append(
                    [
                        after["novel"]["hits"],
                        after["novel"]["pairs"],
                        after["retention"]["hits"],
                        100 * lost / before["retention"]["hits"],
                    ]
                )
            values = [f"{mean(a):.2f}" for a in zip(*stats, strict=True)]
            values[-1] += "%"
            table.append([title + " " + label, len(stats), *values])
    message = "新编 32 道偏好题与 32 道旧能力题，均换情境和问法。4B 保护版额外使用 32 条无标签旧验证题，限制权重变化在这些输入方向的投影。其余教学样本相同。旧能力丢失率仅统计各自原先正确的题。"
    return table, message


def paired(curve):
    analyses = {}
    for mode in ("mix", "balanced", "active", "randomorder", "sparse"):
        analyses[mode] = {
            int(f.stem.split("-")[1]): get(f)["trace"]
            for f in Path().glob(mode + "-*-00.json")
        }
    if curve[-1]["t"] == 1000:
        analyses["balanced"][31] = curve
    table = []
    for test, base, title in [
        ("mix", "balanced", "交错与分类"),
        ("sparse", "balanced", "八专家与全量"),
        ("active", "randomorder", "按错误选课与随机"),
    ]:
        pairs = sorted(analyses[test].keys() & analyses[base].keys())
        if not pairs:
            continue
        delta = []
        for seed in pairs:
            a, b = analyses[test][seed], analyses[base][seed]
            assert a[-1]["t"] == b[-1]["t"]
            delta.append(
                [
                    a[2]["live"]["new"] - b[2]["live"]["new"],
                    a[-1]["saved"]["new"] - b[-1]["saved"]["new"],
                    a[-1]["saved"]["loss"] - b[-1]["saved"]["loss"],
                ]
            )
        table.append(
            [
                title,
                len(pairs),
                *[f"{mean(z):+.2f}" for z in zip(*delta, strict=True)],
                sum(x[1] > 0 and x[2] <= 0 for x in delta),
            ]
        )
    return table


def courses():
    records = [get(p) for p in sorted(Path().glob("schedule-*.json"))]
    if not records:
        return []
    rows = get("fresh.json")["retention"]
    tag = sha("fresh.json")
    assert tag == get("protection.json")["sha"]
    table = []
    for key, title in [
        ("base", "出厂"),
        ("randomorder", "随机选课"),
        ("active", "按错误选课"),
        ("coverage", "保底后按错误选课"),
    ]:
        results = []
        minimum = []
        for r in records:
            assert r["tag"] == tag and r["rollback"]
            if key != "base":
                path = Path(f"{key}-{r['seed']}-00.json")
                run = get(path)
                assert (
                    run["sha"] == r["snapshots"][key] == sha(path.with_suffix(".npz"))
                )
                minimum.append(min(run["count"]))
            base = r["results"]["base"]["retention"]
            state = r["results"][key]
            lost = sum(
                before == row["y"] and after != before
                for before, after, row in zip(
                    base["pred"], state["retention"]["pred"], rows, strict=True
                )
            )
            results.append(
                [
                    state["novel"]["hits"],
                    state["novel"]["paired"],
                    state["retention"]["hits"],
                    100 * lost / base["hits"],
                ]
            )
        figures = [f"{mean(values):.2f}" for values in zip(*results, strict=True)]
        figures[-1] += "%"
        table.append(
            [title, len(records), f"{mean(minimum):.1f}" if minimum else "—", *figures]
        )
    return table


def decode_summary():
    from statistics import median

    data = [get(p) for p in sorted(Path().glob("decode[34]*-*.json"))]
    digest = sha("decode_plan.json")
    prompts = {}
    responses = {}
    for r in data:
        assert r["protocol"] == digest
        size = "35" if r["slots"] else "4"
        assert r["digest"] == get(f"fit{size}-31.json")["digest"]
        for item in r["rows"]:
            prompts.setdefault(item["question"], set()).add(tuple(item["prompt_ids"]))
            if size == "35":
                key = item["question"], item["arm"]
                responses.setdefault(key, set()).add(tuple(item["ids"]))
    table = []
    for slots in sorted({r["slots"] for r in data}):
        runs = [r for r in data if r["slots"] == slots]
        peak = max(r["peak_gib"] for r in runs)
        name = f"35B · {slots} 槽" if slots else "4B"
        for arm, desc in (("base", "出厂"), ("trained", "更新")):
            rows = [v for r in runs for v in r["rows"] if v["arm"] == arm]
            counts = [a["count"] for a in rows]
            length = (
                str(min(counts))
                if min(counts) == max(counts)
                else f"{min(counts)}–{max(counts)}"
            )
            volume = "—"
            wait = "—"
            if slots:
                volume = f"{median(a['decode']['requested_bytes'] / 2**20 / max(a['count'] - 1, 1) for a in rows):.1f}"
                wait = f"{median(100 * a['decode']['io_wait_s'] / (a['seconds'] - a['first_s']) for a in rows):.1f}%"
            table.append(
                [
                    name + " " + desc,
                    len(rows),
                    length,
                    f"{peak:.2f}",
                    f"{median(a['seconds'] for a in rows):.2f}",
                    f"{median(a['tps'] for a in rows):.1f}",
                    volume,
                    wait,
                ]
            )
    note = "预热后每次清空上下文，依次回答写作、解释、编程三题，贪心生成至多 96 个 token。两款模型加载同一批例题训练的各自增量，出厂档关闭增量。每个进程测两档，共用峰值。耗时中位数包含预填充，4B 还包含本机 HTTP。解码速度取后端计时中位数，4B 用 llama-server，35B 用 MLX。35B 预填充固定每批 7 个 token。调入量按解码每 token 请求的专家数据计算，等待比例含读盘和线程同步。"
    if any(r["slots"] == 0 for r in data) and responses:
        note += (
            " 两款模型的三条输入 token 序列一致。"
            if all(len(v) == 1 for v in prompts.values())
            else " 两款模型输入文本相同，分词结果有差异。"
        )
    if len({r["slots"] for r in data if r["slots"]}) > 1:
        n = sum(len(v) == 1 for v in responses.values())
        note += f" 在已测 35B 容量中，{n}/6 组题目与权重组合生成的 token 序列完全一致。"
    return table, note


def order_results():
    cases = [get(p) for p in sorted(Path().glob("ordercheck-*.json"))]
    if not cases:
        return [], ""
    items = []
    for s in cases:
        assert (
            s["rollback"] and s["identical"] and s["tag"] == get("plan.json")["blind"]
        )
        traces = {}
        for mode in ("matched", "mix"):
            run = get(f"{mode}-{s['seed']}-00.json")
            assert run["sha"] == s["snapshots"][mode]
            traces[mode] = run["trace"]
        assert traces["matched"][-1]["candidate"] == traces["mix"][-1]["candidate"]
        items.append((traces, s["results"]))
    rows = []
    for name, label in (
        ("base", "出厂"),
        ("matched", "分类巩固"),
        ("mix", "交错巩固"),
        ("common", "终点复习库重拟合"),
    ):
        values = []
        for traces, test in items:
            path = traces.get(name, traces["mix"])
            state = (
                path[0]["saved"]
                if name == "base"
                else path[-1]["trial" if name == "common" else "saved"]
            )
            values.append(
                [
                    state["new"],
                    test[name]["hits"],
                    test[name]["paired"],
                    100 * state["loss"] / path[0]["saved"]["old"],
                ]
            )
        means = [f"{mean(x):.2f}" for x in zip(*values, strict=True)]
        means[-1] += "%"
        rows.append([label, len(items), *means])
    net = [v["mix"]["hits"] - v["matched"]["hits"] for _, v in items]
    gain = sum(n > 0 for n in net)
    loss = sum(n < 0 for n in net)
    early = mean(
        t["mix"][2]["live"]["new"] - t["matched"][2]["live"]["new"] for t, _ in items
    )
    msg = f"两种顺序使用相同的课内题序与每次替换决定。第 100 轮交错组相对分类组的监测题得分差为 {early:+.2f} 道，两组此时接触的课程范围不同。全部 {len(net)} 组在第 1,000 轮复习库和重拟合权重逐项相同。每 50 轮验证选出的巩固版本可能不同。比较巩固版在原留出题上的得分，交错组胜 {gain}、平 {len(net) - gain - loss}、负 {loss}。末列使用固定旧题。"
    return rows, msg
