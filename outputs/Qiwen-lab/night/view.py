from html import escape as esc

from common_night import write


def table(title, heads, body):
    if not body:
        return "<section><h2>" + title + "</h2><p>等待本机完成这组对照。</p></section>"
    return (
        "<section><h2>"
        + title
        + '</h2><div class="scroll"><table><thead><tr>'
        + "".join("<th>" + x + "</th>" for x in heads.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + esc(str(v)) + "</td>" for v in row) + "</tr>"
            for row in body
        )
        + "</tbody></table></div></section>"
    )


def graph(c, series, limit, unit, floor=0):
    def x(i):
        return 58 + 830 * i / 1000

    def y(n):
        return 224 - 198 * (n - floor) / (limit - floor)

    out = (
        '<svg viewBox="0 0 915 262" role="img" aria-label="'
        + esc("、".join(a[0] for a in series))
        + '">'
    )
    for j in range(5):
        n = floor + (limit - floor) * j / 4
        out += f'<path d="M58 {y(n)} H888" stroke="#e4e5ef"/><text x="46" y="{y(n) + 5}" text-anchor="end">{n:g}{unit}</text>'
    for t in range(0, 1001, 100):
        out += f'<text x="{x(t)}" y="250" text-anchor="middle">{t}</text>'
    for label, color, fn in series:
        pts = " ".join(f"{x(p['t'])},{y(fn(p))}" for p in c)
        out += f'<polyline fill="none" points="{pts}" stroke="{color}" stroke-width="3.4" stroke-linejoin="round"/>'
        for p in c:
            value = fn(p)
            out += f"""<circle cx="{x(p["t"])}" cy="{y(value)}" r="4.5" fill="{color}" stroke="white"><title>第 {p["t"]} 轮 · {label} {value:g}{unit}</title></circle>"""
    return (
        '<div class="key">'
        + "".join(
            f'<b class="c{color[1:]}">● {label}</b>' for label, color, fn in series
        )
        + "</div>"
        + out
        + "</svg>"
    )


def answer_chart(rows):
    if not rows:
        return ""
    chart = [
        "<section><h2>教育后，更会辨别还是更常说“是”？</h2>",
        '<div class="key"><b class="c0d7b69">● 应答“是”的准确率</b><b class="c5846cc">● 应答“否”的准确率</b></div>',
        f'<svg viewBox="0 0 910 {42 + 48 * len(rows)}" role="img" aria-label="按正确答案分组的准确率">',
    ]
    for tick in (0, 25, 50, 75, 100):
        x = 175 + 6.35 * tick
        chart.append(
            f'<path d="M{x} 28 V{40 + 48 * len(rows)}" stroke="#e4e5ef"/><text x="{x}" y="18" text-anchor="middle">{tick}%</text>'
        )
    for i, row in enumerate(rows):
        y = 34 + i * 48
        chart.append(f'<text x="0" y="{y + 21}">{esc(row[0])}</text>')
        for j, color in enumerate(("#0d7b69", "#5846cc")):
            width = 6.35 * float(row[j + 3].rstrip("%"))
            chart.append(
                f'<rect x="175" y="{y + 18 * j}" width="{width:.2f}" height="12" rx="4" fill="{color}"/><text x="{182 + width}" y="{y + 12 + 18 * j}">{esc(row[j + 3])}</text>'
            )
    return "".join(chart) + "</svg></section>"


def speed_bars(rows):
    items = [
        (row[0].removesuffix(" 更新"), float(row[3]), float(row[5]))
        for row in rows
        if row[0].endswith(" 更新")
    ]
    if len(items) < 2:
        return ""
    out = [
        "<section><h2>加载增量后，速度和内存怎样取舍？</h2>",
        "<p>左侧为自由生成的解码速度中位数，右侧为两档共用的进程物理峰值。两栏均从零开始，单位不同。</p>",
        f'<svg viewBox="0 0 920 {50 + 46 * len(items)}" role="img" aria-label="加载增量后不同配置的解码速度和峰值内存">',
        '<text x="155" y="20">解码速度 · token/s</text><text x="560" y="20">峰值内存 · GiB</text>',
    ]
    for j, (label, peak, rate) in enumerate(items):
        y = 38 + 46 * j
        out.append(f'<text x="0" y="{y + 18}">{esc(label)}</text>')
        for x, value, limit, color in [
            (155, rate, max(1, max(v[2] for v in items)), "#0d7b69"),
            (560, peak, max(12, max(v[1] for v in items)), "#5846cc"),
        ]:
            width = 278 * value / limit
            out.append(
                f'<rect x="{x}" y="{y}" width="278" height="24" rx="5" fill="#eef0f6"/><rect x="{x}" y="{y}" width="{width:.1f}" height="24" rx="5" fill="{color}"/><text x="{x + 288}" y="{y + 18}">{value:g}</text>'
            )
    return "".join(out) + "</svg></section>"


def decisions(groups):
    if not groups:
        return ""
    result = [
        '<section class="cases"><h2>把同一件事换个说法，回答会跟着变吗？</h2><p>点击展开已测课程。每条事实左侧是老师给的原答案和新答案。右侧是第 500 轮、继续原偏好和改学新偏好的模型回答。最后一列按新答案核对，悬停可看原始分数。这里展示全部目标课事实，两种题序重复使用相同题目。</p>'
    ]
    for group in groups:
        t = group["round"]
        result.append(
            f"<details><summary>{esc(group['course'])} · 题序 {group['seed']} · 第 {t} 轮</summary>"
        )
        for key, label in (("same", "课堂问法"), ("paraphrase", "换种说法")):
            result.append(
                f'<p><b>{label}</b>　{esc(group["questions"][key])}？</p><div class="scroll"><table><thead><tr><th>事实</th><th>原 → 新</th><th>500 轮</th><th>保留至 {t} 轮</th><th>反转至 {t} 轮</th></tr></thead><tbody>'
            )
            for row in group["rows"]:
                old = row["initial"]
                result.append(
                    f"<tr><td>{esc(row['q'])}</td><td>{'否是'[old]} → {'否是'[1 - old]}</td>"
                )
                for col, (no, yes) in enumerate(row["scores"][key]):
                    pred = int(yes > no)
                    css, mark = (
                        ("", "")
                        if col < 2
                        else (("c0d7b69", "✓ ") if pred != old else ("cbd542c", "× "))
                    )
                    result.append(
                        f'<td class="{css}" title="否 {no:g} ／ 是 {yes:g}">{mark}{"否是"[pred]}</td>'
                    )
                result.append("</tr>")
            result.append("</tbody></table></div>")
        result.append("</details>")
    return "".join(result) + "</section>"


def matrix_chart(rows):
    if not rows:
        return ""
    out = [
        '<section><h2>换问法后，哪些课程容易混淆？</h2><p>每行是一类题，色深表示该类题中模型选中这一列的比例。绿色为正确，橙色为误分。数字是题数。</p><div class="scroll"><table><thead><tr><th>实际 ／ 预测</th>'
    ]
    out.extend(f"<th>{esc(row[0])}</th>" for row in rows)
    out.append("</tr></thead><tbody>")
    for i, row in enumerate(rows):
        total = sum(row[1:])
        out.append(f"<tr><td>{esc(row[0])} · {total} 题</td>")
        for j, n in enumerate(row[1:]):
            rgb = "27,167,142" if i == j else "232,126,66"
            ratio = n / total if total else 0
            out.append(
                f'<td style="background:rgba({rgb},{0.54 * ratio:.3f})" title="{ratio:.1%}">{n}</td>'
            )
        out.append("</tr>")
    return "".join(out) + "</tbody></table></div></section>"


def render(r):
    c = r["curve"]
    p = c[-1]
    violet = "#5846cc"
    teal = "#0d7b69"
    orange = "#bd542c"
    charts = graph(
        c,
        [
            ("临时权重新题", violet, lambda z: 100 * z["live"]["new"] / 64),
            ("巩固版新题", teal, lambda z: 100 * z["saved"]["new"] / 64),
        ],
        100,
        "%",
    )
    forgetting = graph(
        c,
        [
            ("临时权重丢题", orange, lambda z: z["live"]["loss"]),
            ("巩固版丢题", teal, lambda z: z["saved"]["loss"]),
        ],
        max(12, max(z[k]["loss"] for z in c for k in ("live", "saved"))),
        "",
    )
    changes = graph(
        c,
        [
            ("即时专家", violet, lambda z: z.get("live_experts", 0)),
            ("巩固专家", teal, lambda z: z["experts"]),
        ],
        max(24, max(z.get("live_experts", 0) for z in c)),
        "",
    )
    cards = "".join(
        f"<div><small>{k}</small><strong>{v}</strong></div>"
        for k, v in [
            ("完成教学", str(p["t"]) + " 轮"),
            ("恢复核对", str(r["restores"]) + " / 10"),
            ("主实验峰值", str(round(r["peak"], 2)) + " GiB"),
            ("保留版本", "第 " + str(p["selected"]) + " 轮"),
        ]
    )
    guide = (
        '<section class="guide"><h2>研究结论 · 点击标题查看证据</h2>'
        + "".join(
            f'<p><a href="#{anchor}">{esc(label)} ↘</a>　{esc(text)}</p>'
            for anchor, label, text in r.get("highlights", [])
        )
        + "<small>单机单路运行，原始模型保持不变。增量限于最后一层，实验使用合成课程。</small></section>"
    )
    if r.get("next_steps"):
        guide += (
            "<section><h2>下一轮建议（尚未验证）</h2><ol>"
            + "".join(f"<li>{esc(x)}</li>" for x in r["next_steps"])
            + "</ol></section>"
        )
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{r["title"]}</title><style>
    *{{box-sizing:border-box}} body{{margin:0;background:#f5f6fb;color:#232440;font:16px/1.7 -apple-system,'PingFang SC',sans-serif}} main{{max-width:1040px;margin:auto;padding:32px 20px 60px}}header{{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between}}h1{{font-size:28px;margin:8px 0}}h2{{font-size:19px;margin:0 0 12px}}a{{color:#5545c7;text-decoration:none}}section,.cards div{{border:1px solid #e0e2ef;border-radius:18px;background:white;padding:24px;margin:16px 0}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.cards div{{margin-bottom:0}}strong{{display:block;font-size:24px;color:#5241be}}small,p{{color:#5b607b}}p{{margin:6px 0}}.c5846cc{{color:#5846cc}}.c0d7b69{{color:#0d7b69}}.cbd542c{{color:#bd542c}}.key{{display:flex;gap:20px;flex-wrap:wrap;font-size:14px}}svg{{width:100%;display:block;margin-top:8px}}text{{fill:#646780;font-size:14px}}table{{width:100%;white-space:nowrap;border-collapse:collapse;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}}td,th{{padding:10px;border-bottom:1px solid #ebecf4}}th{{background:#f5f4ff}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}@media(max-width:670px){{.cards{{grid-template-columns:repeat(2,1fr)}}section,.cards div{{padding:14px}}strong{{font-size:21px}}}}@media print{{section{{break-inside:avoid}}}}
    .guide p{{margin:0 0 14px}}.guide a{{font-weight:600}}section:target{{outline:2px solid #5846cc}}section{{scroll-margin-top:16px}}
    .cases summary{{cursor:pointer;font-weight:600;color:#5241be;padding:12px 0}}.cases details{{border-top:1px solid #e4e5ef;margin-top:12px}}.cases td:first-child{{white-space:normal;min-width:178px}}.cases table{{margin-bottom:18px}}.cases tbody tr:nth-child(4n+3),.cases tbody tr:nth-child(4n){{background:#f7f8fc}}
    </style></head><body><main><header><h1>{r["title"]}</h1><a href="http://127.0.0.1:18770/growth">返回学习实验室 ↗</a></header>
    <small>新加坡时间 {r["time"][:19].replace("T", " ")}　·　{esc(r["stage"])}　·　刷新查看最近一次记录</small>
    <div class="cards">{cards}</div>{guide}<section><h2>多教几轮，能留下多少进步？</h2><p>{r["findings"]}</p>{charts}<small>横轴为教学轮次。悬停数据点可读数。曲线使用 64 道固定监测题，下方盲测另外出题。</small></section>
    <section><h2>学新东西时，曾答对的旧题丢了几道？</h2>{forgetting}<p>出厂答对 41 道旧题，丢 3 道就超过 5%。</p></section>
    <section><h2>最后一层有多少专家发生变化？</h2>{changes}<p>主实验有 {r["nonzero"]} 次重启加载了非零增量。其他重启复核的是出厂状态。每次都比较 112 道题的原始分数。</p></section>"""
    page += table(
        "换材料、换问法 · 新盲测",
        "35B 答对/64 整对/32 原件/16 清晨/16 创作/16 通知/16",
        r["blind"],
    )
    page += table(
        "同样的 64 对例题，4B 和 35B 学得怎样？",
        "模型 配对次数 盲测均值/64 整对均值/32 旧题均值/48 原对现错率",
        r["comparison"],
    )
    page += table(
        "4B · 用验证题筛选更新强度（补充实验）",
        "策略 盲测均值/64 旧题均值/48 原对现错率",
        r["scale_rows"],
    )
    page += table(
        "不同教学方式 · 监测题均值",
        "策略 次数 轮次 即时/64 巩固/64 巩固丢题 即时专家数",
        r["trials"],
    )
    page += table(
        "相同输入序列 · 不同缓存容量",
        "每层槽数 次数 112题全一致 峰值GiB 出厂token/s 巩固token/s",
        r["memory"],
    )
    page += table(
        "同一种子下的差值 · 前者减后者",
        "前者与后者 组数 第100轮新题差 巩固新题差 巩固丢题差 进步且未多丢题",
        r["paired_tests"],
    )
    page += table(
        "缩减缓存后，判断会不会变？",
        "槽数 每批token 同分/112 同答案/112 同批长度同分/112 逐token一致次数",
        r["paging"],
    )
    page += "<p>" + esc(r["paging_note"]) + "</p>"
    page += table(
        "4B · 保护旧能力的权重方向",
        "版本 次数 新题/32 整对/16 旧能力/32 原对现错率",
        r["protected"],
    )
    page += "<p>" + esc(r["method"]) + "</p>"
    page += table(
        "35B · 400 轮内怎么分配课程？",
        "策略 次数 最少课量 新题/32 整对/16 旧能力/32 原对现错率",
        r["schedules"],
    )
    page += "<p>" + esc(r["course_note"]) + "</p>"
    page += speed_bars(r["decode_rows"])
    page += table(
        "同题自由生成 · 内存、用时与换页",
        "模型 请求数 生成token 峰值GiB 耗时秒 解码token/s 调入MiB/token 等待占比",
        r["decode_rows"],
    )
    page += "<p>" + esc(r["decode_note"]) + "</p>"
    page += table(
        "保持同一批复习内容，只改变上课顺序",
        "策略 组数 监测/64 留出/64 留出整对/32 原对现错率",
        r["order_rows"],
    )
    page += "<p>" + esc(r["order_note"]) + "</p>"
    page += table(
        "换成相反问法，判断会跟着改变吗？",
        "模型 次数 正问/32 反问/32 总分/64 整组/16 旧能力/64 原对现错率 原留出/64 原旧题丢失率 目标",
        r["cross_rows"],
    )
    page += "<p>" + esc(r["cross_note"]) + "</p>"
    page += answer_chart(r["response_rows"])
    page += table(
        "成对判断 · 一正一反两条事实",
        "题组与模型 次数 题对数 应答是的准确率 应答否的准确率 实际答是比例 整对全对 同答 整对答反",
        r["response_rows"],
    )
    page += "<p>" + esc(r["response_note"]) + "</p>"
    page += table(
        "不带复习库重启，能否接着学？",
        "方式 教学对数 正问/32 反问/32 总分/64 整组/16 旧能力/48 原对现错率",
        r.get("online", []),
    )
    page += (
        "<p>"
        + esc(r.get("protocol", ""))
        + "</p><p>"
        + esc(r.get("parity", ""))
        + "</p>"
    )
    page += table(
        "千轮只靠增量续学 · 偏好不变时",
        "轮次 题序数 同问法/32 换问法/32 旧能力/48 原对现错率",
        r.get("stable", []),
    )
    page += "<p>" + esc(r.get("drift_note", "")) + "</p>"
    if len(r.get("stable", [])) >= 2:
        page += graph(
            [
                {"t": row[0], "original": float(row[2]), "reword": float(row[3])}
                for row in r["stable"]
            ],
            [
                ("同问法答对数", teal, lambda v: v["original"]),
                ("换问法答对数", violet, lambda v: v["reword"]),
            ],
            32,
            "",
        )
    page += table(
        "只改一门课，其他课会受影响吗？",
        "轮次 配对组数 同问法分差 保留组换问法 反转组换问法 换问法分差 整对差 其他课误伤 换问法误伤 旧能力误伤",
        r.get("interventions", []),
    )
    page += "<p>" + esc(r.get("drift_result", "")) + "</p>"
    page += decisions(r.get("walkthrough", []))
    page += table(
        "仅靠反馈，能发现哪门课变了吗？",
        "提示依据 不变路径 全程误报 变化路径 检出 百轮内检出 延迟中位数 其他课误报 目标",
        r.get("alarm_rows", []),
    )
    page += "<p>" + esc(r.get("alarm_note", "")) + "</p>"
    page += table(
        "巩固时保护旧能力，能减少误伤吗？",
        "方法 配对数 同问法差 换问法差 补充题差 换问整对差 补充整对差 其他课误伤 旧题丢失 补充旧题丢失 目标",
        r.get("projection_rows", []),
    )
    page += "<p>" + esc(r.get("projection_note", "")) + "</p>"
    page += table(
        "只在需要的课程使用新权重，能避免误伤吗？",
        "方法 配对数 同问/8 同问差 整对差 换问/8 换问差 换问整对差 最坏误伤 旧题相对出厂丢失",
        r.get("route_rows", []),
    )
    page += "<p>" + esc(r.get("route_note", "")) + "</p>"
    page += table(
        "一次前向能否选对增量？",
        "槽数/分批 进程 选新权重 选择一致 同配置分数一致 与原记录分数一致 与原记录判断一致 峰值GiB 固定毫秒 切换毫秒",
        r.get("live_rows", []),
    )
    page += "<p>" + esc(r.get("live_note", "")) + "</p>"
    page += table(
        "选用新权重后，究竟纠正了几次判断？",
        "题组与配置 方法 对照答对 错转对 对转错 净增 反转后答对 旧题损失",
        r.get("outcome_rows", []),
    )
    page += "<p>" + esc(r.get("outcome_note", "")) + "</p>"
    page += table(
        "诊断提示和分类各自带来的损失",
        "诊断条件 配对数 同问差 换问/8 换问差 换问整对差 最坏误伤 旧题相对出厂丢失",
        r.get("error_rows", []),
    )
    page += "<p>" + esc(r.get("error_note", "")) + "</p>"
    page += matrix_chart(r.get("class_matrix", []))
    lessons = r.get("lesson_rows", [])
    page += table(
        "先回答，再看答案 · 每百轮相对出厂的变化",
        "截至轮次 题序数 出厂% 续学% 教学题差 整对增量 新事实同问法差 新事实换问法差",
        lessons,
    )
    if len(lessons) >= 2:
        points = [
            {
                "t": row[0],
                "exercise": float(row[4]),
                "direct": float(row[6]),
                "alternate": float(row[7]),
            }
            for row in lessons
        ]
        bound = 4 * (
            1
            + int(
                max(
                    abs(v[k])
                    for v in points
                    for k in ("exercise", "direct", "alternate")
                )
                // 4
            )
        )
        page += "<section><h2>从熟悉句式到陌生场景 · 准确率差（百分点）</h2>"
        page += graph(
            points,
            [
                ("教学题", teal, lambda v: v["exercise"]),
                ("新事实同问法", violet, lambda v: v["direct"]),
                ("新事实换问法", orange, lambda v: v["alternate"]),
            ],
            bound,
            "",
            floor=-bound,
        )
        page += "</section>"
    page += "<p>" + esc(r.get("lesson_note", "")) + "</p>"
    page += table(
        "缩小专家缓存，在线学习的每一步还能复现吗？",
        "槽数 组数 峰值GiB 低于8GiB 教学秒数 更新一致 终测一致",
        r.get("capacity_rows", []),
    )
    page += "<p>" + esc(r.get("capacity_note", "")) + "</p>"
    page += f"<p>限四类合成偏好与二选一判断。每次抽样共用相同考题。4B 使用稠密层 LoRA，35B 使用 MoE 专家增量，量化与推理后端不同。调度器记录 {len(r['errors'])} 次未完成尝试，详见晨报。</p></main></body></html>"
    for anchor, title in [
        ("order", "保持同一批复习内容，只改变上课顺序"),
        ("policies", "同一种子下的差值 · 前者减后者"),
        ("outcomes", "选用新权重后，究竟纠正了几次判断？"),
        ("live", "一次前向能否选对增量？"),
        ("budget", "缩小专家缓存，在线学习的每一步还能复现吗？"),
        ("speed", "加载增量后，速度和内存怎样取舍？"),
        ("resume", "不带复习库重启，能否接着学？"),
        ("transfer", "千轮只靠增量续学 · 偏好不变时"),
        ("shift", "只改一门课，其他课会受影响吗？"),
        ("gate", "只在需要的课程使用新权重，能避免误伤吗？"),
        ("blind", "同样的 64 对例题，4B 和 35B 学得怎样？"),
    ]:
        page = page.replace(
            "<section><h2>" + title, f'<section id="{anchor}"><h2>' + title, 1
        )
    write("night.html", page)
