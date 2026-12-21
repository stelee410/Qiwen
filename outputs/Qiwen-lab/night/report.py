"""No model required. Rebuild the morning report only from durable measured records."""

import itertools
import json
from pathlib import Path
from statistics import mean, median

from capacity_summary import summarize as capacity_summary
from change_alarm import summarize as alarm_summary
from common_night import get, save, sha, stamp, write
from consolidation_summary import summarize as consolidation_summary
from cross_summary import response_shift
from cross_summary import summarize as cross_summary
from drift_summary import summarize as drift_summary
from drift_summary import walkthrough
from findings import courses, decode_summary, order_results, paging, preserve
from findings import paired as paired_trials
from lesson_scores import summarize as lesson_summary
from live_summary import diagnostic, paired_outcomes
from live_summary import summarize as live_summary
from online_summary import summary as online_summary
from overview import highlights
from route_summary import summarize as route_summary
from view import render

NAMES = {
    "balanced": "分类复习",
    "recent": "只留最近 64 对",
    "mix": "交错复习",
    "sparse": "仅保留最强 8 个专家",
    "active": "按验证错误分配课程",
    "coverage": "保底后按错误选课",
    "randomorder": "等量随机课",
    "noise": "随机交换标签",
    "reverse": "反向教育",
}


def meanstr(a):
    return f"{mean(a):.2f}" if a else "待测"


def table(heads, body):
    return [
        "| " + " | ".join(map(str, row)) + " |"
        for row in [heads, ["---"] * len(heads), *body]
    ]


def report():
    files = sorted(Path().glob("main-31-??.json"))
    if not files:
        return
    main = [get(f) for f in files]
    for f, r in zip(files, main, strict=True):
        assert r["sha"] == sha(f.with_suffix(".npz"))
    curve = [
        {k: v for k, v in p.items() if k not in ("scores", "candidate")}
        for r in main
        for p in r["trace"]
    ]
    assert [p["t"] for p in curve] == list(range(0, curve[-1]["t"] + 1, 50))
    last = curve[-1]
    baseline = curve[0]["live"]
    correct = baseline["old"]
    status = (
        get("status.json") if Path("status.json").exists() else {"state": "starting"}
    )
    done = status["state"] == "stopped"
    ledger = (
        [
            json.loads(x)
            for x in Path("ledger.jsonl").read_text().splitlines()
            if x.strip()
        ]
        if Path("ledger.jsonl").is_file()
        else []
    )
    errors = [r["task"] for r in ledger if not r["ok"]]
    supplements = [get(p) for p in sorted(Path().glob("supplement_failure_*.json"))]
    errors.extend(" ".join(r["command"]) for r in supplements)
    restores = sum(r["restored"] == 112 for r in main)
    nonzero = sum(
        a["selected"] > 0 and b["restored"] == 112 for a, b in itertools.pairwise(main)
    )
    peak = max(r["memory"]["peak_physical"] for r in main) / 2**30
    tps = median(r["speed"]["tps"] for r in main)
    trials = []
    for mode, name in NAMES.items():
        runs = [get(f) for f in sorted(Path().glob(mode + "-*-00.json"))]
        if mode == "balanced" and last["t"] == 1000:
            runs.append({"trace": curve})
        points = [r["trace"][-1] for r in runs]
        if not points:
            continue
        avg = lambda key, field, points=points: meanstr([p[key][field] for p in points])
        trials.append(
            [
                name,
                len(points),
                points[0]["t"],
                avg("live", "new"),
                avg("saved", "new"),
                avg("saved", "loss"),
                meanstr([p["live_experts"] for p in points]),
            ]
        )
    paired = []
    for p in sorted(Path().glob("eval4-*.json")):
        other = Path(str(p).replace("eval4-", "eval35-"))
        if not other.exists():
            continue
        a, b = get(p), get(other)
        assert a["rollback"] and b["rollback"]
        f4 = get(str(p).replace("eval", "fit"))
        f35 = get(str(other).replace("eval", "fit"))
        assert (
            f4["indices"] == f35["indices"]
            and a["digest"] == f4["digest"]
            and b["digest"] == f35["digest"]
        )
        paired.append(
            [
                a["results"]["base"],
                a["results"]["trained"],
                b["results"]["base"],
                b["results"]["trained"],
            ]
        )
    true_guard = [v["y"] for v in get("../phase13/items.json")["guard"]]

    def forgetting(before, after):
        correct = before["guard"]["hits"]
        count = sum(
            x == y and z != y
            for x, z, y in zip(
                before["guard"]["pred"], after["guard"]["pred"], true_guard, strict=True
            )
        )
        return 100 * count / correct

    comparison = []
    for i, name in enumerate(["4B 出厂", "4B 同量教学", "35B 出厂", "35B 同量教学"]):
        if not paired:
            break
        comparison.append(
            [
                name,
                len(paired),
                *[
                    meanstr([z[i][k][field] for z in paired])
                    for k, field in [
                        ("blind", "hits"),
                        ("blind", "paired"),
                        ("guard", "hits"),
                    ]
                ],
            ]
        )
        comparison[-1].append(
            meanstr([forgetting(z[i - i % 2], z[i]) for z in paired]) + "%"
        )
    extra = [get(p) for p in sorted(Path().glob("extra-*.json"))]
    memory = []
    for n in sorted({r["slots"] for r in extra}):
        rr = [r for r in extra if r["slots"] == n]
        memory.append(
            [
                n,
                len(rr),
                sum(r["match"] == 112 for r in rr),
                round(max(r["memory"]["peak_physical"] for r in rr) / 2**30, 2),
                *[
                    round(
                        median(
                            v["tps"]
                            for r in rr
                            for v in r["measurements"]
                            if v["kind"] == k
                        ),
                        1,
                    )
                    for k in "AB"
                ],
            ]
        )
    current = stamp()
    title = "栖问 · 夜间研究晨报" if done else "栖问 · 夜间研究进度"
    s = last["saved"]
    live = last["live"]
    stage = (
        "实验已停止"
        if done
        else "最近记录 " + str(status.get("task") or status["state"])
    )
    findings = f"第 {last['t']} 轮的临时权重答对 {live['new']}/64，巩固版保留第 {last['selected']} 轮，答对 {s['new']}/64。相对出厂净变化 {s['new'] - baseline['new']:+d} 道。原本正确的 {correct} 道旧题中丢了 {s['loss']} 道，遗忘率 {s['loss'] / correct:.1%}。"
    risk = max(p["saved"]["loss"] for p in curve)
    rows = [
        [
            p["t"],
            p["live"]["new"],
            p["saved"]["new"],
            p["saved"]["old"],
            p["saved"]["loss"],
            p["selected"],
            p["experts"],
        ]
        for p in curve
    ]
    md = [
        "# " + title,
        "",
        current + " · 新加坡时间 · " + stage,
        "",
        findings,
        "",
        f"主实验已完成 {restores} 次独立进程恢复，每次逐项核对 112 道题的两个原始分数。其中 {nonzero} 次恢复了非零增量，其余恢复了出厂状态。另有 {sum(r['nonzero'] and r['match'] == 112 for r in extra)} 次复核最终增量成功。",
        "",
        f"巩固版本在监测中最多丢失 {risk}/{correct} 道原本答对的旧题。验证集筛选不能保证每次都低于 5%。原始模型新题 {baseline['new']}/64，旧题 {correct}/48。",
        "",
        "## 新情境盲测",
        "",
    ]
    blind = []
    if Path("eval35-31.json").exists():
        arms = get("eval35-31.json")["results"]
        for k, name in [
            ("base", "出厂"),
            ("live", "第 1000 轮即时"),
            ("consolidated", "重启后的巩固版"),
        ]:
            b = arms[k]["blind"]
            blind.append([name, b["hits"], b["paired"], *b["group"]])
        md += table(
            [
                "35B",
                "答对 /64",
                "整对 /32",
                "原件 /16",
                "清晨 /16",
                "创作 /16",
                "通知 /16",
            ],
            blind,
        )
        md += [
            "",
            f"在新材料和新问法上，巩固版比原模型净变化 {blind[-1][1] - blind[0][1]:+d} 道。该结果与上面的固定监测题分开解读。",
        ]
    else:
        md += ["等待完整盲测。"]
    md += ["", "## 小模型与大模型", ""]
    md += (
        table(
            [
                "同一批样本",
                "配对次数",
                "盲测均值 /64",
                "整对均值 /32",
                "旧题均值 /48",
                "原对现错率",
            ],
            comparison,
        )
        if paired
        else ["等待两组都完成。"]
    )
    if paired:
        gaps = [r[1]["blind"]["hits"] - r[2]["blind"]["hits"] for r in paired]
        md += [
            "",
            f"受教育 4B 与出厂 35B 在同一盲测上的平均分差为 {mean(gaps):+.2f} 道。{len(gaps)} 组中有 {sum(g >= 0 for g in gaps)} 组追平或超过出厂 35B。",
        ]
    md += [
        "",
        "每次两种模型使用相同的 64 对教学样本，末层分别加载稠密 FFN 和 MoE 秩一增量。4B 为本地 GGUF 加 LoRA，约束“是、否”单词输出，35B 用 MLX 比较同一对词。推理后端、量化和结构不同。多次抽样共用相同考题，不能当成更多独立题目。",
        "",
        "## 复习策略对照",
        "",
    ]
    md += (
        table(
            ["策略", "次数", "轮次", "即时 /64", "巩固 /64", "巩固丢题", "即时专家数"],
            trials,
        )
        if trials
        else ["等待对照结果。"]
    )
    md += [
        "",
        "按错误分配课程使用验证集的分组错误数，和随机课程仅比较相同的 400 轮。这是监督信号驱动的选课。稀疏实验按范数保留至多八个专家。各列取已完成运行的均值。最近窗口与全反向标签是单次参考。",
        "",
        "## 成长与遗忘",
        "",
    ] + table(
        [
            "轮次",
            "即时 /64",
            "巩固 /64",
            "旧题 /48",
            "原对现错",
            "保留轮次",
            "巩固专家数",
        ],
        rows,
    )
    md += [
        "",
        "## 内存与推理",
        "",
        f"主实验各学习进程物理峰值最大为 {peak:.2f} GiB。单次推理使用 128 个专家槽，48 token 短文解码速度中位数 {tps:.1f} token/s。固定复习库 {main[-1]['bank_bytes'] / 2**20:.2f} MiB，每份学习权重 512 KiB。训练临时矩阵、输入分片、历史快照和原始实验数据另计。",
        "",
    ]
    md += (
        table(
            [
                "槽数",
                "次数",
                "112 题一致次数",
                "峰值 GiB",
                "出厂 token/s",
                "巩固 token/s",
            ],
            memory,
        )
        if memory
        else ["等待不同槽数的复测。"]
    )
    md += [
        "",
        "分槽复测把相同 token 逐一输入，交替切换出厂和巩固权重，排除前 16 个 token。与自由生成的速度分开解读。",
        "",
        "## 证据与边界",
        "",
        "每轮用一对带标签的正反例。四类合成偏好各 250 对，包含模板组合与重复措辞。固定复习库每类保留 16 对，每轮重拟合一次。每 50 轮只按两组验证集筛选。主实验按类别连续教学，冻结原始模型。没有执行真实工具或写入个人记忆。",
        "",
        "这次实验衡量特定偏好的二选一迁移和遗忘。千轮是监督更新次数，不代表无人指导时会持续进步。复习库容量固定，原始实验档案仍随运行数量增加。",
        "",
        f"主任务与补充任务中有 {len(errors)} 次尝试未正常完成。失败与重试均保留。"
        + ("最近涉及 " + "、".join(errors[-5:]) if errors else ""),
        "",
        "[实验约定](plan.json) · [教学流](stream.json) · [盲题](blind.json) · [运行记录](ledger.jsonl) · [图形报告](night.html)",
    ]
    scales = [get(p) for p in sorted(Path().glob("scale4-*.json"))]
    scale_rows = []
    if scales:
        md += [
            "",
            "## 4B 自动选择更新强度",
            "",
            f"共 {len(scales)} 次验证选择，其中 {sum(r['pick'] == 0 for r in scales)} 次回退出厂权重。这里只比较相同抽样的配对结果。",
            "",
        ]
        rows = []
        for name in ["出厂", "固定强度", "验证选择"]:
            panel = []
            for f in sorted(Path().glob("scale4-*.json")):
                d = get(f if name == "验证选择" else str(f).replace("scale4", "eval4"))
                panel.append(d["results"]["base" if name == "出厂" else "trained"])
            rows.append(
                [
                    name,
                    *[
                        meanstr([z[k]["hits"] for z in panel])
                        for k in ("blind", "guard")
                    ],
                ]
            )
            rows[-1].append(
                meanstr(
                    [
                        forgetting(x["results"]["base"], y)
                        for x, y in zip(scales, panel, strict=True)
                    ]
                )
                + "%"
            )
        scale_rows = rows
        md += table(["4B", "盲测均值 /64", "旧题均值 /48", "原对现错率"], rows)
    comparisons = paired_trials(curve)
    checks, description = paging(extra)
    protected, method = preserve()
    md += [
        "",
        "## 按同一抽样种子比较教学策略",
        "",
        "取前者减后者。新题分差为正代表进步，丢题差为负代表少遗忘。末列统计巩固版新题提高且没有多丢旧题的组数。只计两组都有结果的种子。",
        "",
    ]
    md += table(
        [
            "前者与后者",
            "组数",
            "第 100 轮即时新题差",
            "终点巩固新题差",
            "终点丢题差",
            "兼顾组数",
        ],
        comparisons,
    )
    md += ["", "## 小内存下判断会不会变", "", description, ""]
    md += table(
        [
            "槽数",
            "每批 token",
            "同分 /112",
            "同答案 /112",
            "同批长度同分 /112",
            "逐 token 一致次数",
        ],
        checks,
    )
    md += ["", "## 限制 4B 更新方向的补充实验", "", method, ""]
    if protected:
        md += table(
            ["版本", "次数", "新题 /32", "整对 /16", "旧能力 /32", "原对现错率"],
            protected,
        )
    schedules = courses()
    course_note = "四门课合计 400 对。保底策略每 50 轮先为每门课安排 8 对，其余 18 对按验证错误分配。最少课量为每组学得最少的一门课的对数，再跨种子取平均。仅比较同组巩固权重。测试题与上表共享，不参与选课或挑选权重。"
    if schedules:
        md += ["", "## 35B 按错误选课时要不要保证各课的学习量", "", course_note, ""]
        md += table(
            [
                "策略",
                "次数",
                "最少课量",
                "新题 /32",
                "整对 /16",
                "旧能力 /32",
                "原对现错率",
            ],
            schedules,
        )
    order_rows, order_note = order_results()
    if order_rows:
        md += ["", "## 固定每次淘汰决定后，交错教学还有优势吗", "", order_note, ""]
        md += table(
            ["策略", "组数", "监测 /64", "留出 /64", "留出整对 /32", "原对现错率"],
            order_rows,
        )
    decode_rows, decode_note = decode_summary()
    if decode_rows:
        md += ["", "## 4B 与 35B 单路自由生成", "", decode_note, ""]
        md += table(
            [
                "模型",
                "请求数",
                "生成 token",
                "峰值 GiB",
                "耗时秒",
                "解码 token/s",
                "调入 MiB/token",
                "等待占比",
            ],
            decode_rows,
        )
    response_rows, response_note = response_shift(paired)
    if response_rows:
        md += [
            "",
            "## 得分提高时，肯定和否定两类判断都变准了吗",
            "",
            response_note,
            "",
        ]
        md += table(
            [
                "题组与模型",
                "次数",
                "题对数",
                "应答是的准确率",
                "应答否的准确率",
                "实际答是比例",
                "整对全对",
                "同答",
                "整对答反",
            ],
            response_rows,
        )
    cross_rows, cross_note = cross_summary()
    md += ["", "## 学到规则，还是偏向某个答案？", "", cross_note, ""]
    if cross_rows:
        md += table(
            [
                "模型",
                "次数",
                "正问 /32",
                "反问 /32",
                "总分 /64",
                "整组 /16",
                "旧能力 /64",
                "原对现错率",
                "原留出 /64",
                "原旧题丢失率",
                "目标",
            ],
            cross_rows,
        )
    else:
        md += ["[正反问复验](polarity_plan.json) 已排队，等待两款模型的同组测量完成。"]
    online, protocol, parity = online_summary()
    md += ["", "## 重启后只加载权重，能否接着学？", "", protocol, "", parity, ""]
    if online:
        md += table(
            [
                "方式",
                "教学对数",
                "正问 /32",
                "反问 /32",
                "总分 /64",
                "整组 /16",
                "旧能力 /48",
                "原对现错率",
            ],
            online,
        )
    stable, interventions, drift_note, drift_result = drift_summary()
    md += ["", "## 在线学习一千轮，中途改变一门课会怎样？", "", drift_note, ""]
    if stable:
        md += table(
            ["轮次", "题序数", "同问法 /32", "换问法 /32", "旧能力 /48", "原对现错率"],
            stable,
        )
    md += ["", drift_result, ""]
    if interventions:
        md += table(
            [
                "轮次",
                "配对组数",
                "同问法分差",
                "保留组换问法",
                "反转组换问法",
                "换问法分差",
                "整对差",
                "其他课误伤",
                "换问法误伤",
                "旧能力误伤",
            ],
            interventions,
        )
    alarm_rows, alarm_note = alarm_summary()
    projection_rows, projection_note = consolidation_summary()
    md += ["", "## 仅靠反馈，能发现哪门课变了吗？", "", alarm_note, ""]
    md += table(
        [
            "提示依据",
            "不变路径",
            "全程误报",
            "变化路径",
            "检出",
            "百轮内检出",
            "延迟中位数",
            "其他课误报",
            "目标",
        ],
        alarm_rows,
    )
    md += ["", "## 巩固时保护旧能力，能减少误伤吗？", "", projection_note, ""]
    if projection_rows:
        md += table(
            [
                "方法",
                "配对数",
                "同问法差",
                "换问法差",
                "补充题差",
                "换问整对差",
                "补充整对差",
                "其他课误伤",
                "旧题丢失",
                "补充旧题丢失",
                "目标",
            ],
            projection_rows,
        )
    route_rows, route_note = route_summary()
    md += ["", "## 只在需要的课程使用新权重，能避免误伤吗？", "", route_note, ""]
    if route_rows:
        md += table(
            [
                "方法",
                "配对数",
                "同问/8",
                "同问差",
                "整对差",
                "换问/8",
                "换问差",
                "换问整对差",
                "最坏误伤",
                "旧题相对出厂丢失",
            ],
            route_rows,
        )
    live_rows, live_note = live_summary()
    error_rows, matrix, error_note = diagnostic()
    md += ["", "## 一次前向能否选对增量？", "", live_note, ""]
    if live_rows:
        md += table(
            [
                "槽数 / 分批",
                "进程",
                "选新权重",
                "选择一致",
                "同配置分数一致",
                "与原记录分数一致",
                "与原记录判断一致",
                "峰值GiB",
                "固定毫秒",
                "切换毫秒",
            ],
            live_rows,
        )
    outcome_rows, outcome_note = paired_outcomes()
    if outcome_rows:
        md += ["", "## 选用新权重后，究竟纠正了几次判断？", "", outcome_note, ""]
        md += table(
            [
                "题组与配置",
                "方法",
                "对照答对",
                "错转对",
                "对转错",
                "净增",
                "反转后答对",
                "旧题损失",
            ],
            outcome_rows,
        )
    if error_rows:
        md += ["", "## 诊断提示和分类各自带来的损失", "", error_note, ""]
        md += table(
            [
                "诊断条件",
                "配对数",
                "同问差",
                "换问/8",
                "换问差",
                "换问整对差",
                "最坏误伤",
                "旧题相对出厂丢失",
            ],
            error_rows,
        )
        md += [""] + table(
            ["实际 / 预测", "原件", "清晨", "创作", "通知", "其他"], matrix
        )
    lesson_rows, lesson_note = lesson_summary()
    capacity_rows, capacity_note = capacity_summary()
    md += ["", "## 答案揭晓前，模型是否已经进步？", "", lesson_note, ""]
    if lesson_rows:
        md += table(
            [
                "截至轮次",
                "题序数",
                "出厂%",
                "续学%",
                "教学题差",
                "整对增量",
                "新事实同问法差",
                "新事实换问法差",
            ],
            lesson_rows,
        )
    md += ["", "## 缩小专家缓存，在线学习的每一步还能复现吗？", "", capacity_note, ""]
    if capacity_rows:
        md += table(
            ["槽数", "组数", "峰值GiB", "低于8GiB", "教学秒数", "更新一致", "终测一致"],
            capacity_rows,
        )
    guide = highlights(
        capacity_rows,
        decode_rows,
        comparison,
        online,
        stable,
        interventions,
        route_rows,
    )
    if live_rows:
        line = live_rows[-1]
        guide.append(
            [
                "live",
                "单次前向验证",
                f"已复核 {sum(r[1] for r in live_rows)}/4 个进程。{line[0].split()[0]} 槽下，按题选择后的原始分数与同配置独立核对一致 {line[4]} 次。进程峰值 {line[7]} GiB。此项衡量执行一致性，不代表分类或回答一定正确。",
            ]
        )
    if outcome_rows:
        full, mid, low = outcome_rows[1::2]
        guide.append(
            [
                "outcomes",
                "按提示切换的实际收益",
                f"换问法后，完整题组纠正 {full[3]} 次，也改错 {full[4]} 次，从 {full[2]} 到 {full[6]}。现场子集在 128 槽从 {mid[2]} 到 {mid[6]}，86 槽从 {low[2]} 到 {low[6]}。本次切换减少了旧题损失，迁移收益仍不稳定。",
            ]
        )
    if order_rows and len(order_rows) >= 3:
        a, b = order_rows[1:3]
        guide.insert(
            3,
            [
                "order",
                "先学哪门课",
                f"固定复习库每次替换的 {b[1]} 组对照中，千轮后分类与交错巩固的留出题均分分别为 {a[3]}/64 和 {b[3]}/64。",
            ],
        )
    if len(comparisons) == 3:
        sparse, active = comparisons[1:]
        guide.insert(
            4,
            [
                "policies",
                "更新哪些专家、教什么题",
                f"按增量大小只留 8 个专家，千轮巩固后相对不限制专家数的监测题分差为 {sparse[3]} 道。400 轮按错误选课相比随机选课，巩固后监测新题分差为 {active[3]} 道，旧题丢失数之差为 {active[4]} 道。",
            ],
        )
    next_steps = [
        "把 86 槽、预填充每批 7 个 token 作为 8 GiB 进程预算的起点。固定分批方式，再用长对话测峰值、首字延迟和持续生成速度。",
        "优先改善对不同问法的识别。固定教学量，比较多种表述混教与重复原句。另留全新事实和新问法，同时检查答对数、成对答对数及遗忘率。",
        "在同一个人的连续课程中，分别测试只检索记忆、只增加概念、更新专家和保持原样。增加需要实际选择工具并填对参数的本地模拟任务。只有新任务有收益、旧能力损失受控且重启能复现时，才考虑自动保存增量。",
    ]
    intro = [
        "## 先看结论",
        "",
        "**重启会丢掉未保存的学习成果，保存增量后可以接着学。持续运行和受教能否让模型越来越聪明，还要看它能否换个问法也答对，同时保住旧能力。本轮尚未同时做到。**",
        "",
        "单机单路运行，原始模型保持不变。动态更新限于最后一层。以下结果来自合成课程，峰值指推理进程的物理内存，不含其他进程。",
        "",
    ]
    intro.extend(f"- **{label}**　{text}" for _, label, text in guide)
    intro += [
        "",
        *(
            ["![千轮教学与短文本生成两张关键图](morning.svg)", ""]
            if done and Path("morning.svg").is_file()
            else []
        ),
        "[按问题浏览图表和逐题记录](night.html) · [本机学习实验室](http://127.0.0.1:18770/night) · [实验方案和证据位置](README.md)",
        "",
        "## 下一轮建议（尚未验证）",
        "",
        *[f"{i}. {v}" for i, v in enumerate(next_steps, 1)],
        "",
        "## 千轮复习库主实验",
        "",
    ]
    md[4:4] = intro
    if Path("notes.md").exists():
        md += ["", Path("notes.md").read_text()]
    if Path("audit.md").exists():
        md += ["", Path("audit.md").read_text()]
    write("晨报.md", "\n".join(md) + "\n")
    summary = {
        "title": title,
        "time": current,
        "stage": stage,
        "findings": findings,
        "highlights": guide,
        "next_steps": next_steps,
        "outcome_rows": outcome_rows,
        "outcome_note": outcome_note,
        "curve": curve,
        "blind": blind,
        "restores": restores,
        "nonzero": nonzero,
        "peak": peak,
        "trials": trials,
        "comparison": comparison,
        "scale_rows": scale_rows,
        "memory": memory,
        "errors": errors,
        "paired_tests": comparisons,
        "paging": checks,
        "paging_note": description,
        "protected": protected,
        "method": method,
        "schedules": schedules,
        "course_note": course_note,
        "decode_rows": decode_rows,
        "decode_note": decode_note,
        "order_rows": order_rows,
        "order_note": order_note,
        "cross_rows": cross_rows,
        "cross_note": cross_note,
        "alarm_rows": alarm_rows,
        "alarm_note": alarm_note,
        "projection_rows": projection_rows,
        "projection_note": projection_note,
        "live_rows": live_rows,
        "live_note": live_note,
        "error_rows": error_rows,
        "error_note": error_note,
        "class_matrix": matrix,
        "route_rows": route_rows,
        "route_note": route_note,
        "lesson_rows": lesson_rows,
        "lesson_note": lesson_note,
        "capacity_rows": capacity_rows,
        "capacity_note": capacity_note,
        "online": online,
        "stable": stable,
        "interventions": interventions,
        "walkthrough": walkthrough(),
        "drift_note": drift_note,
        "drift_result": drift_result,
        "protocol": protocol,
        "parity": parity,
        "response_rows": response_rows,
        "response_note": response_note,
    }
    save("summary.json", summary)
    render(summary)


if __name__ == "__main__":
    report()
