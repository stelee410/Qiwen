"""Supplementary measurements displayed separately from precommitted results."""

import json
from html import escape


def section(out, table):
    d = json.loads((out / "extra.json").read_text())
    rows = d["rows"]
    again = json.loads((out / "revisit_audit.json").read_text())["groups"]
    g = d["groups"]
    title = {
        "pipefixed": "原题 · 冻结",
        "pipeline": "原题 · 在线",
        "fresh": "新题 · 在线",
    }
    scores = d["scores"]
    stats = []
    for key in title:
        for s, kind in [("new", "陌生任务"), ("long", "连续长答")]:
            v = g[key][s]
            stats.append(
                [
                    title[key],
                    kind,
                    *[f"{x:.2f}" for x in v["rounds"]],
                    f"<b>{v['tps']:.2f}</b>",
                    f"{v['slowest']:.2f}",
                    f"{v['above']}/{v['windows']}",
                    f"{v['p95_ms']:.1f}",
                    f"{v['read_mib']:.1f}",
                ]
            )
    heat = []
    names = ["地铁触摸图", "潮池观察", "图书修复 SQL", "失重物理课", "流式 CSV 代码"]
    prompts = json.loads((out / "fresh1.json").read_text())["runs"]
    for j, name in enumerate(names):
        for i in (1, 2):
            t = rows[f"fresh{i}"]["tasks"][j]
            blocks = "".join(
                f'<span class="{"pass" if v >= 25 else "miss"}">{v:.2f}</span>'
                for v in t["blocks"]
            )
            heat.append(
                [
                    name,
                    i,
                    t["steps"] + 1,
                    f"{t['tps']:.2f}",
                    f"{t['ttft_s']:.3f}",
                    f"{t['wait_ms']:.2f}",
                    blocks,
                ]
            )
    details = "".join(
        f"<details><summary>{name} · {len(x['ids'])} token</summary><pre>{escape(x['text'])}</pre></details>"
        for name, x in zip(names, prompts)
    )
    raw = "　".join(f'<a href="{k}.json">{k}</a>' for k in rows)
    p = scores["fresh"]
    a = rows["fresh1"]["learning"]
    roll = p["rolling"]
    orig = scores["pipeline"]["rolling"]
    verdict = "通过" if p["passed"] else "未通过"
    return f"""<p>首版连续长答未过线。随后提前提交共享专家计算，用另一组全新问题复验。测试机为 128 GiB 的 M5 Max，8 GiB 按推理进程峰值验收。下方分别列出两次实验，所有速度均为解码 token/s。</p>
<section><div class="hero"><div><small>留出新题 · 两轮合并</small><br><strong>{g["fresh"]["new"]["tps"]:.2f}</strong></div>
<div><small>留出长答 · 两轮合并</small><br><strong>{g["fresh"]["long"]["tps"]:.2f}</strong></div></div>
<h3>留出验证{verdict} · {p["met"]} / 10 次达到 25 token/s</h3>
<p>最慢整题 {p["minimum"]:.2f}，完整 64 步窗口 {p["above"]} / {p["windows"]} 达标，最慢窗口 {p["slowest"]:.2f}。追加在线组含回归共比对 {d["match"]:,} / {d["total"]:,} 个相同输出 ID，进程峰值 {d["peak"]:.3f} GiB。</p></section>
<h2>追加实验　把共享专家计算提前</h2>
<p>复用同一套在线预测器，调整 MLX 提交顺序，让共享专家计算有机会与补读重叠。原题冻结与在线组都使用这项优化，新题仅跑在线和常驻参考。原题两轮按在线、冻结、冻结、在线顺序运行。</p>
{table("执行方式 场景 首轮 次轮 合并速度 最慢窗口 达标窗口 P95毫秒 读取MiB/步", stats)}
<p>最后保持学习开启，回切到首版提交顺序，<a href="revisit_audit.json">单轮复测</a>原题为 {again["new"]:.2f} 和 {again["long"]:.2f}。没有把回切结果并入两轮成绩。在线与冻结的差异才能用来估计学习本身的影响。</p>
<h2>留出验证　逐题检查持续速度</h2>
<p>前 3 题最多生成 160 token，后 2 题最多 512 token。每格为独立的连续 64 步，橙色表示低于 25。首字耗时单列。</p>
{table("全新任务 轮 输出数 整题速度 首字秒 等待毫秒/步 每64步速度", heat)}
<p>补充检查每个可能起点，包括末尾不足一格的部分。留出组最慢连续 64 步为 {roll["lowest"]:.2f} token/s，原题在线组为 {orig["lowest"]:.2f}。这些滑动窗口彼此重叠，只用于定位低谷。</p>
<p>留出第一轮共有 {a["samples"]:,} 个预测样本。冻结影子评分和在线 Brier 误差分别为 {a["loss0"]:.5f} 和 {a["loss"]:.5f}，预取命中 {a["hits0"]:,} → {a["hits"]:,}，误读 {a["waste0"]:,} → {a["waste"]:,}。</p>
{details}
<p><a href="../extra_plan.md">追加协议</a>　<a href="extra.csv">追加 CSV</a>　<a href="extra.json">追加审计</a></p>
<p style="overflow-wrap:anywhere">{raw}</p>
<div class="tag">ORIGINAL TRIAL　/　预先登记的第一版</div><h2>首版　沿用原执行顺序</h2>"""
