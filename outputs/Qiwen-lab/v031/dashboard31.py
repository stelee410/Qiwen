"""Standalone benchmark page with switchable comparable rounds. No network."""

from pathlib import Path
import sys, json, html
from score import load


def render(out):
    data = load(out / "summary.json")
    arms = data["groups"]
    r = data["rows"]
    g = arms["gpu"]
    s = arms["sync"]
    runs = load(out / "sustained.json")
    label = {"old": "v0.30 重跑", "sync": "关闭预取", "gpu": "异步预取"}

    def bar(a):
        v = a["tps"]
        return f'<div class="line"><div class="fill" style="width:{min(100, v / 40 * 100):.3f}%"></div></div><b>{v:.2f}</b>'

    def bench(k):
        a = arms[k]
        return f"""<tr><td>{label[k]}</td><td><a href="{k}1.json">{r[k + "1"]["tps"]:.2f}</a></td><td><a href="{k}2.json">{r[k + "2"]["tps"]:.2f}</a></td>
        <td><b>{a["tps"]:.2f}</b></td><td>{a["peak"]:.3f}</td><td>{a["p95"]:.1f}</td><td>{a["first_s"]:.2f}</td><td>{a["short_s"]:.2f}</td><td>{a["wait_ms"]:.2f}</td><td>{a["read_mib"]:.2f}</td></tr>"""

    def audit(name, file, row):
        return f"""<tr><td><a href="{file}.json">{name}</a></td><td>{row["tps"]:.2f}</td><td>{row["peak"]:.3f}</td><td>{row["p95"]:.1f}</td><td>{row["match"]}/{row["total"]}</td><td>{row["disk_ratio"]:.1%}</td></tr>"""

    audits = "".join(
        audit(name, k, r[k])
        for k, name in [
            ("gpu1", "完整轮 · 含 ARC"),
            ("gpu2", "性能轮"),
            ("legacy", "v0.30 原始压力题"),
            ("extra", "新题 · 开启"),
            ("extra_sync", "新题 · 关闭"),
        ]
    )
    audits += "".join(
        audit("长回答 · " + label[k], "long_" + k, runs[k]) for k in ["gpu", "sync"]
    )
    bars = ""
    for mark, doc in [
        ("合并", arms),
        ("第一轮", {k: r[k + "1"] for k in arms}),
        ("第二轮", {k: r[k + "2"] for k in arms}),
    ]:
        bars += f'<details class="chart" {"open" if mark == "合并" else ""}><summary>{mark}　·　token/s</summary>'
        bars += (
            "".join(
                f'<div class="row"><span>{label[k]}</span>{bar(doc[k])}</div>'
                for k in arms
            )
            + "</details>"
        )
    arc = load(out / "gpu1.json")["runs"][3:]
    wrong = (
        "、".join(
            html.escape(f"{x['name']} 选 {x['text'].strip()}，答案 {x['expected']}")
            for x in arc
            if x["text"].strip() != x["expected"]
        )
        or "无"
    )
    rows = ""
    for name, title in [
        ("gpu1", "第一轮"),
        ("gpu2", "第二轮"),
        ("extra", "新题"),
        ("long_gpu", "长回答"),
    ]:
        for x in load(out / (name + ".json"))["runs"][:3]:
            dec = x["decode"]
            rows += f"""<details><summary>{title}　/　{html.escape(x["name"])}　 ·　{len(x["latency"]) / sum(x["latency"]):.2f} tok/s　·　预取命中 {dec["useful"]}/{dec["issued"]}</summary>
            <p>输入 {len(x["prompt"])} 个 token，输出 {len(x["ids"])} 个 token，首字 {x["ttft"]:.2f} 秒。以下为实际生成片段。</p><pre>{html.escape(x["text"])}</pre></details>"""
    head = "主测试合并达标" if data["goal"] else "主集未达标"
    text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>栖问 0.31 · 专家预测与异步预加载</title><style>{Path("../v030bench/style.css").read_text()}
    .row{{display:grid;grid-template-columns:105px 1fr 55px;align-items:center;gap:12px;margin:10px 0}}
    .row b{{text-align:right}}.line{{height:14px;background:#315b51;position:relative;border-radius:3px}}
    .line:after{{content:"";position:absolute;top:-3px;bottom:-3px;left:62.5%;width:2px;background:#ffc078}}
    .fill{{height:100%;background:#7ab6ac;border-radius:3px}}.row:last-child .fill{{background:#c3ef8c}}
    .chart,.chart[open]{{background:none;padding:12px 0;border-color:#427369}}
    .chart summary{{color:#d9efdc}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
    .split{{display:flex;height:18px;border-radius:4px;overflow:hidden;margin:18px 0}}
    .split span:first-child{{background:#126d5b}}.split span:nth-child(2){{background:#72b6a3}}.split span:last-child{{background:#d58d47}}
    .tip{{font-weight:600;color:#176c56}}a{{text-underline-offset:3px}}footer{{row-gap:8px}}
    </style></head><body><main><header><b>栖问　/　实验 0.31</b><div><a href="metrics.csv">成绩 CSV</a>　<a href="summary.json">汇总 JSON</a></div></header>
    <p class="tag">QWEN3.5-35B-A3B　 /　 4 BIT　 /　 SINGLE SESSION</p>
    <h1>提前一层读专家，<br>能把生成速度提到每秒 25 个 token 吗？</h1>
    <p>{data["hardware"]["device"]["device_name"]} · 128 GiB 统一内存 · 8 GiB 推理进程预算 · 40 层 · 每层 256 选 8</p>
    <section><div class="hero"><div><strong>{g["tps"]:.2f}</strong> token/s<br>预取开启　·　峰值 {g["peak"]:.3f} GiB</div>
    <div><h3>{head}，{"两轮均达标" if data["all_rounds"] else "仍有轮次未达标"}</h3>
    对比关闭预取 {data["gain"]:+.1%}，对比上一版重跑 {data["gain_old"]:+.1%}。每轮 381 个解码步。橙线标记 25 token/s，展开查看分轮结果。</div></div>
    <p style="margin:0 0 18px;font-size:16px;color:#e8f4ef">独立复测　·　新题 {r["extra"]["tps"]:.2f} token/s　·　长回答 {runs["gpu"]["tps"]:.2f} token/s　·　长回答匹配 {runs["gpu"]["match"]}/{runs["gpu"]["total"]} 个 ID</p>
    {bars}</section>
    <h2>01　同机对照</h2><p>点击分轮速度可查看原始记录。合并速度按总生成步数除以总耗时计算。P95 为解码单步延迟。512 和短题列为首字等待秒数，排除加载与分词。</p>
    <div class="scroll"><table><thead><tr><th>方案</th><th>第一轮</th><th>第二轮</th><th>合并 tok/s</th><th>峰值 GiB</th><th>P95 ms</th><th>512 首字 s</th><th>短题首字 s</th><th>读盘等待 ms/步</th><th>MiB/步</th></tr></thead>
    {"".join(bench(k) for k in arms)}</table></div>
    <h2>02　预取的收益与代价</h2>
    <p class="tip">两轮共发起 {g["issued"]:,} 次预取，命中 {g["precision"]:.1%}，覆盖真实缺页的 {g["coverage"]:.1%}。</p>
    <div class="split">{"".join(f'<span style="width:{n / g["issued"]:.5%}"></span>' for n in [g["ready"], g["useful"] - g["ready"], g["wasted"]])}</div>
    <p>深绿为整组提前就绪的有效读取 {g["ready"]:,} 条，浅绿为整组尚未完成时命中的 {g["useful"] - g["ready"]:,} 条，橙色为误读 {g["wasted"]:,} 条。每步可见读盘等待减少 {s["wait_ms"] - g["wait_ms"]:.2f} ms，读取量增加 {g["read_mib"] / s["read_mib"] - 1:.1%}。其他耗时差异无法全部归因于预取。</p>
    <p>离线校准在 384 个位置上生成建议，Core ML 计划中的 {data["ane_layers"]}/39 个卷积首选 ANE。在线用 MLX GPU 预测下一层候选，CPU 用 GCD 异步读取。原始路由确认后才交换槽位。<a href="calibration.json">逐层校准曲线</a></p>
    <h2>03　输出一致性与长回答</h2><p>ARC-Challenge 测试集前 20 题，常驻与预取版分别答对 {data["arc"]["resident"]}、{data["arc"]["gpu1"]} 题。错题为 {wrong}。磁盘比例为进程解码读取计数除以逻辑读取量。</p>
    <div class="scroll"><table><thead><tr><th>测试</th><th>tok/s</th><th>峰值 GiB</th><th>P95 ms</th><th>匹配 ID</th><th>磁盘比例</th></tr></thead>{audits}</table></div>
    <p>8 GiB 为进程峰值目标，未对整机限内存。主表使用完整指令，历史压力题单独比较。长回答和新题各一轮，未混入主成绩。</p>
    <h2>04　逐题输出</h2>{rows}
    <footer><a href="../plan.md">测试协议</a> · <a href="sustained.json">长回答数据</a> · <a href="tests.log">回归测试</a> · <a href="../../v030bench/run01/index.html">v0.30 成绩</a></footer></main></body></html>"""
    (out / "index.html").write_text(text)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
