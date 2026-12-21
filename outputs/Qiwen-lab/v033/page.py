"""Offline benchmark notebook. Never fetch data or render raw model text as HTML."""

import sys, json, html
from pathlib import Path
from html.parser import HTMLParser
from score import load, check


def table(head, rows):
    th = "".join(f"<th>{v}</th>" for v in head.split())
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def line(t):
    return [
        f"{t['tps']:.2f}",
        f"{t['wait_ms']:.2f}",
        f"{t['read_mib']:.2f}",
        f"{t['misses']:,}",
        f"{t['hits']:,}",
        f"{t['waste']:,}",
        f"{t['precision']:.1%}",
    ]


def trace(t):
    # Fixed windows preserve local order. The rolling minimum also checks the tail.
    b = t["blocks"]
    samples = "".join(
        f'<div style="height:{min(100, x / 60 * 100):.2f}%;background:{"#338673" if x >= 40 else "#d89451"}" title="第 {j * 64 + 1}–{j * 64 + 64} 步 · {x:.2f} token/s"></div>'
        for j, x in enumerate(b)
    )
    return f'<div class="trace">{samples}</div>'


def page(out):
    data = load(out / "summary.json")
    ctrl = load(out / "controls.json")
    groups = data["groups"]
    rows = data["rows"]
    css = Path("../v030bench/style.css").read_text()
    allrows = []
    compare = []
    traces = []
    memory = []
    changes = []
    details = []
    names = ["中文教材 · 2,048", "英文代码 · 4,096"]
    for j, title in enumerate(names):
        for key, label in [("old", "v0.32"), ("live", "v0.33")]:
            g = groups[key][j]
            compare.append([title, label, *line(g)])
            for i in (1, 2):
                stem = key + str(i)
                d = rows[stem]
                t = d["tasks"][j]
                allrows.append(
                    [
                        title,
                        f'<a href="{stem}.json">{label} · {i}</a>',
                        f"{t['tps']:.2f}",
                        f"{t['ttft_s']:.2f}",
                        f"{t['p95_ms']:.2f}",
                        f"{t['rolling_min']:.2f}",
                        f"{t['rolling_above']} / {t['rolling_n']}",
                        f"{d['peak']:.3f}",
                    ]
                )
                if key == "live":
                    traces.append(
                        f"""<article><b>{title} · 第 {i} 轮</b>{trace(t)}<small>完整窗口 {t["above"]} / {t["windows"]} 达标。最慢滑动窗口从第 {t["worst_start"]} 步开始，{t["rolling_min"]:.2f} token/s。</small></article>"""
                    )
                    changes.append(
                        [
                            title,
                            i,
                            t["promoted"],
                            t["skipped"],
                            t["moves"],
                            f"{t['join_ms']:.1f}",
                            f"{t['ready']:,}",
                            f"{t['hits']:,}",
                        ]
                    )
        r = load(out / "live1.json")["runs"][j]
        details.append(
            f"<details><summary>{title} · 原始输出</summary><pre>{html.escape(r['text']).replace(chr(10), '&#10;')}</pre></details>"
        )
    for i in (1, 2):
        tasks = rows["live" + str(i)]["tasks"]
        items = []
        for t, label in zip(tasks, ["教材后", "代码后"]):
            cells = []
            for j, (a, b) in enumerate(
                zip(data["initial"], t["capacities"], strict=True)
            ):
                bg = "#dce6df" if a == b else "#b5dfce" if b > a else "#f3d4b1"
                cells.append(
                    f'<div style="background:{bg}" title="层 {j} · {a} → {b}"><small>L{j:02d}</small><br>{b - a:+}</div>'
                )
            items.append(
                f'<b>{label} · 总计 {sum(t["capacities"]):,} 槽</b><div class="cells">{"".join(cells)}</div>'
            )
        memory.append(
            f"<details {'open' if i == 1 else ''}><summary>第 {i} 轮逐层变化</summary>{''.join(items)}</details>"
        )
    controls = [
        [f'<a href="{k}.json">{label}</a>', *line(ctrl[k]["aggregate"])]
        for k, label in [
            ("locked", "固定阈值与容量"),
            ("fixed", "只学预取收益"),
            ("reward", "再调内存"),
        ]
    ]
    live = groups["live"]
    verdict = "通过" if data["stable"] else "未通过"
    summary = f"""<p>稳定 40 token/s 验收{verdict}。逐题平均与每一个连续 64 步窗口分别核验。两轮 v0.33 加历史回归，{data["match"]:,} / {data["total"]:,} 个输出 ID 相同。</p>"""
    paired = data["paired"]
    note = "每个窗口对齐相同的输出位置。"
    if paired:
        a, c = paired
        note += f"教材 {a['both_faster']} / {a['blocks']}、代码 {c['both_faster']} / {c['blocks']} 个完整窗口在两轮都快于旧版。"
    report = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>栖问 v0.33 · 调度收益与长回答</title>
<style>{css}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}article{{background:white;padding:18px;border-radius:14px}}.trace{{display:flex;height:118px;align-items:end;gap:2px;position:relative;margin:8px 0}}.trace div{{flex:1}}.trace:after{{content:"";border-top:1px dashed #48554f;position:absolute;bottom:66.67%;width:100%;pointer-events:none}}
.cells{{display:grid;grid-template-columns:repeat(20,1fr);gap:3px;margin:10px 0 18px}}.cells div{{padding:5px 0;text-align:center;border-radius:4px;font-weight:600}}.cells small{{font-weight:400;font-size:10px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 ui-monospace,monospace}}details b{{display:block;margin:16px 0 4px}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr}}.cells{{grid-template-columns:repeat(10,1fr)}}}}
</style><main><header><b>栖问 / 端侧推理实验室</b><a href="../README.md">v0.33 · 研究记录 ↗</a></header>
<div class="tag">QWEN3.5-35B-A3B　/　4 BIT　/　APPLE M5 MAX</div>
<h1>预取更准，实际少等了多久？</h1>{summary}
<section><div class="hero"><div><small>2,048 token · 中文天文教材</small><br><strong>{live[0]["tps"]:.2f}</strong> token/s</div>
<div><small>4,096 token · 英文 Python 项目</small><br><strong>{live[1]["tps"]:.2f}</strong> token/s</div></div>
<h3>v0.33 进程峰值 {data["peak"]:.3f} GiB　/　预算 8 GiB</h3>
<p>本机 128 GiB 统一内存。常驻模型另起进程核对输出。解码按两轮总步数除以总耗时，首字不计入速度。两题均连续生成，保留自然停止条件。</p></section>
<h2>01　同题对比</h2><p>预读命中包含已就绪与尚在读取的专家。等待只统计当前层等待读取完成的时间。读取量包含误读。两轮计数相加。</p>
{table("任务 方案 token/s 等待ms/步 读取MiB/步 缺页 命中 误读 精度", compare)}
<h2>02　连续生成的低谷</h2><p>每根柱为不重叠的连续 64 步。悬停查看速度，虚线是 40 token/s，橙色低于目标。下表另用逐步滑动窗口覆盖题尾。</p><div class="grid">{"".join(traces)}</div>
{table("任务 版本与轮次 token/s 首字秒 P95毫秒 最慢64步 达标滑窗 进程峰值GiB", allrows)}
<p>{note}</p><h2>03　预测器做了哪些调整？</h2><p>新增和取消以同一时刻的 0.5 概率阈值为参照。就绪数只统计消费时整组已完成的命中。等待完成毫秒数为同步等待异步预读的累计时间。</p>
{table("任务 轮 新增预读 取消预读 转移槽数 等待完成ms 已就绪 总命中", changes)}
<p>逐层所列为相对初始容量的槽数变化，绿色增加，橙色减少。每槽 1.6875 MiB。另有 80 个独立预读槽。悬停查看绝对容量。</p>
{"".join(memory)}
<h2>04　把两项策略拆开测</h2><p>使用相同的 v0.33 执行实现，在 v0.32 五道原题上各跑一次。三个方案都学习概率。只用于机制检查，不并入长答成绩。</p>
{table("变化 token/s 等待ms/步 读取MiB/步 缺页 命中 误读 精度", controls)}
<h2>05　逐 token 回归</h2>
<p>历史回归 {rows["regression"]["match"]:,} / {rows["regression"]["total"]:,} 个 ID 相同，ARC 子集 {data["arc"][0]} / {data["arc"][1]} 答对。下方保留第一轮在指定长度处截断的原文。</p>
{"".join(details)}
<footer><a href="../plan.md">验收口径</a><a href="metrics.csv">逐题 CSV</a><a href="summary.json">审计</a><a href="ref.json">常驻参考</a><a href="regression.json">历史回归</a><a href="tests.log">自动化测试</a></footer></main></html>"""

    class Check(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "a":
                path = out / dict(attrs)["href"]
                check(path.is_file(), str(path))

    Check().feed(report)
    check(
        report.count('class="trace"') == 4 and report.count('title="层 ') == 160,
        "charts",
    )
    check(
        all(f"{t['tps']:.2f}" in report for g in groups.values() for t in g), "speeds"
    )
    (out / "index.html").write_text(report)


if __name__ == "__main__":
    page(Path(sys.argv[1]))
