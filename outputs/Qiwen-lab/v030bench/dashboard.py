"""Offline, self-contained comparison with per-task timing and question review."""

from pathlib import Path
from html import escape
import json, sys


def read(p):
    return json.loads(p.read_text())


LABEL = {
    "uniform": "固定 LRU",
    "layer": "分层 LRU",
    "native": "原生 C",
    "staged": "C · 中转读",
    "wired": "C · MLX 常驻",
    "native12": "原生 C · 12 GiB",
    "resident": "全量常驻",
}


def page(folder):
    data = read(folder / "summary.json")
    a = data["arms"]
    budget = [k for k in LABEL if a[k]["budget"] == 8]
    best = max(
        (k for k in budget if a[k]["valid"]),
        key=lambda k: a[k]["tps"],
        default="uniform",
    )
    top = a[best]
    h = data["hardware"]
    passed = [LABEL[k] for k in budget if a[k]["pass"]]
    verdict = "达标方案为 " + "、".join(passed) if passed else "暂无方案通过替换门槛"
    ceiling = max(a[k]["tps"] for k in budget) * 1.08
    bars = ""
    table = ""
    for k, name in LABEL.items():
        r = a[k]
        if k in budget:
            bars += f"""<div class="bar {"top" if k == best else ""}"><span>{name}</span>
            <div class="rail"><i style="width:{r["tps"] / ceiling:.3%}"></i></div>
            <b>{r["tps"]:.2f}</b><small>{r["gain"]:+.1%}</small></div>"""
        rep = f"{r['tps_repeat']:.2f}" if r["rounds"] == 2 else "—"
        table += f"""<tr><td><a href="{k}.json">{name}</a></td><td>{r["peak_gib"]:.2f}</td><td>{r["tps_full"]:.2f}</td>
        <td>{rep}</td><td><b>{r["tps"]:.2f}</b></td><td>{r["p95_ms"]:.1f}</td><td>{r["pp512_s"]:.2f}</td>
        <td>{r["short_s"]:.2f}</td><td>{r["read_mib"]:.1f}</td><td>{r["match"]}/{r["total"]}</td>
        <td>{r["arc_correct"]}/20</td><td>{"通过" if r["valid"] else "未通过"}</td></tr>"""
    core = ""
    for b, s in data["shared"].items():
        ne = s["CPU_AND_NE"]
        prefs = "/".join(
            sorted(
                {
                    p[1]
                    .replace("MLNeuralEngineComputeDevice", "ANE")
                    .replace("MLCPUComputeDevice", "CPU")
                    for p in ne["ops"]
                    if p[0].endswith(".conv")
                }
            )
        )
        core += f"""<tr><td>{b} token</td><td>{s["mlx"]["median_us"]:.1f}</td><td>{s["CPU_ONLY"]["median_us"]:.1f}</td><td>{ne["median_us"]:.1f}</td><td>{prefs}</td><td>{ne["rel_l2"]:.2%}</td></tr>"""
    clean = read(folder / "clean/summary.json")
    extra = "".join(
        f'<tr><td><a href="clean/{k}.json">{LABEL[k]}</a></td><td>{v["peak"]:.2f}</td><td>{v["tps"]:.2f}</td><td>{v["p95_ms"]:.1f}</td><td>{v["ttft"]:.2f}</td><td>{v["match"]}/384</td></tr>'
        for k, v in clean.items()
    )
    arc = ""
    ref = read(folder / "resident.json")["runs"]
    inputs = read(Path("arc100.json"))["rows"]
    for r, item in zip(ref[3:], inputs):
        q = item["row"]
        c = q["choices"]
        ans = escape(r["text"].strip())
        ok = ans == r["expected"]
        opts = "".join(
            f"<li>{escape(l)}　{escape(t)}</li>" for l, t in zip(c["label"], c["text"])
        )
        arc += f"""<details {"open" if not ok else ""}><summary>{"✓" if ok else "×"}　{escape(q["id"])}　·　常驻输出 {ans}　标准答案 {escape(r["expected"])}</summary><p lang="en">{escape(q["question"])}</p><ul lang="en">{opts}</ul></details>"""
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>栖问 · 35B 端侧实测</title><style>{Path("style.css").read_text()}</style>
    <main><header><b>栖问　/　实验 0.30</b><div><a href="metrics.csv">下载 CSV</a>　<a href="summary.json">汇总 JSON ↗</a></div></header>
    <p class="tag">QWEN3.5-35B-A3B　 /　 4 BIT　 /　 MLX GPU</p>
    <h1>8 GiB 进程预算下，<br>35B 每秒能生成多少 token？</h1>
    <p>{escape(h["device"]["device_name"])} · {h["device"]["memory_size"] / 2**30:.0f} GiB 统一内存 · macOS {h["os"]} · 单会话串行 · 每层 256 选 8</p>
    <section><div class="hero"><div><strong>{top["tps"]:.2f}</strong> token/s<br>{LABEL[best]}　·　峰值 {top["peak_gib"]:.2f} GiB</div>
    <div><h3>{verdict}</h3>以固定 LRU 为基准，解码吞吐至少提高 10%，P95 恶化不超过 5%。同时检查内存、换页和逐 token 一致性。</div></div>
    {bars}<p>柱长从零起算，右列为相对固定 LRU 的变化。每组两轮，按总 token 数和总耗时计算。重测次数有限，排名可能变化。</p></section>
    <h2>01　性能与回答一致性</h2><p>前五行均为 8 GiB 档。点方案名查看每步耗时、输出和路由统计。小屏可横向滚动。</p>
    <div class="scroll"><table><thead><tr><th>方案</th><th>峰值 GiB</th><th>完整轮</th><th>性能轮</th><th>合并 tok/s</th><th>P95 ms</th><th>512 首字 s</th><th>短题首字 s</th><th>MiB/步</th><th>一致 ID</th><th>ARC</th><th>基本校验</th></tr></thead><tbody>{table}</tbody></table></div>
    <p>首字计时从输入已分词提示开始。解码和读取量均不含首字。完整轮每组 404 个输出 ID，性能轮另有 384 个。常驻仅做完整轮。进程峰值取三个计数器的最大值，未对整机限内存。基本校验检查预算、首尾 swap 和一致性。</p>
    <h3 style="margin-top:30px;color:#123b34">独立复测 · 完整的 512-token 指令</h3>
    <p>原始压力题在指令中间插入了记录，只作性能对照。复测将 26 笔记录置于完整指令之后，另两题保持原样。下面为独立一轮，未并入主表。</p>
    <div class="scroll"><table><thead><tr><th>方案</th><th>峰值 GiB</th><th>解码 tok/s</th><th>P95 ms</th><th>512 首字 s</th><th>一致 ID</th></tr></thead>{extra}</table></div>
    <h2>02　神经网络引擎适合哪种输入？</h2>
    <p>首层共享专家单独运行，表内为单次调用中位数，单位为微秒。计算计划代表编译器首选设备，未采集硬件计数器。Core ML 转换使用 FP16，MLX 使用原始 4 bit 权重。</p>
    <div class="scroll"><table><thead><tr><th>输入长度</th><th>MLX GPU</th><th>仅 CPU</th><th>允许 CPU 与 ANE</th><th>卷积首选</th><th>相对 L2 误差</th></tr></thead>{core}</table></div>
    <p>独立路由器在允许 ANE 的单 token 模式下，128 个位置中有 {data["core"]["1"]["CPU_AND_NE"]["agree"]} 个与原始 Top-8 集合一致。完整推理保留原始路由和共享专家。<a href="shared.json">共享专家记录</a>　<a href="core.json">路由记录</a></p>
    <h2>03　查看 ARC-Challenge 逐题答案</h2>
    <p>测试集前 20 题，关闭思考，取首个输出 token。这里列出常驻对照的回答，默认展开错题。这个小样本只用于回归。</p>{arc}
    <footer>栖问研究实验室　·　<a href="../plan.md">首轮协议</a>　<a href="allocation.json">分层槽位</a>　<a href="tests.log">单元测试</a></footer></main></html>"""
    (folder / "index.html").write_text(html)


if __name__ == "__main__":
    page(Path(sys.argv[1]))
