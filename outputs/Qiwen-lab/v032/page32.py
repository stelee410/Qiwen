"""Offline report from audited results only."""

import json, sys
from pathlib import Path
from html import escape


def table(labels, rows):
    head = "".join(f"<th>{t}</th>" for t in labels.split())
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def page(out):
    css = Path("../v030bench/style.css").read_text()
    data = json.loads((out / "summary.json").read_text())
    groups = data["groups"]
    rows = data["rows"]
    runs = [rows["live1"], rows["live2"]]
    names = ["航海定位", "博物馆策展", "依赖规划器", "端侧内存长答", "LRU 长代码"]
    titles = ["陌生任务", "连续长答"]
    methods = ["v0.31", "v0.32 冻结", "v0.32 在线"]
    live = list(groups["live"].values())
    tasks = [r for v in runs for r in v["tasks"]]
    n = sum(t["tps"] >= 25 for t in tasks)
    peak = max(r["peak"] for r in runs + [rows["regression"]])
    ok = data["all_tasks"] and data["all_rounds"]
    a = runs[0]["learning"]
    counts = sum(r["match"] for r in runs + [rows["regression"]])
    total = sum(r["total"] for r in runs + [rows["regression"]])
    bars = ""
    comparison = []
    for title, g in zip(titles, ["new", "long"]):
        for m, method in zip(methods, ["old", "fixed", "live"]):
            r = groups[method][g]
            t = r["tps"]
            if method == "live":
                bars += f"""<div class="bar top"><span>{title}</span><div class="rail"><i style="width:{min(t / 30, 1):.2%}"></i></div><b>{t:.2f}</b><small>{r["above"]}/{r["windows"]}</small></div>"""
            comparison.append(
                [
                    title,
                    m,
                    *[f"{v:.2f}" for v in r["rounds"]],
                    f"<b>{t:.2f}</b>",
                    f"{r['ttft_s']:.3f}",
                    f"{r['p95_ms']:.1f}",
                    f"{r['wait_ms']:.2f}",
                    f"{r['read_mib']:.1f}",
                    f"{r['coverage']:.1%}",
                ]
            )
    heat = []
    for j, name in enumerate(names):
        for i, v in enumerate(runs, 1):
            r = v["tasks"][j]
            blocks = "".join(
                f'<span class="{"pass" if t >= 25 else "miss"}">{t:.2f}</span>'
                for t in r["blocks"]
            )
            heat.append(
                [
                    name,
                    i,
                    r["steps"],
                    f"{r['tps']:.2f}",
                    f"{r['wait_ms']:.2f}",
                    f"{r['read_mib']:.1f}",
                    blocks,
                ]
            )
    learn = []
    for name, t in zip(names + ["整轮"], runs[0]["tasks"] + [runs[0]]):
        l = t["learning"]
        learn.append(
            [
                name,
                f"{l['samples']:,}",
                f"{l['loss0']:.5f}",
                f"{l['loss']:.5f}",
                *[
                    f"{l[k + '0']:,} → {l[k]:,}"
                    for k in ("reads", "hits", "waste", "net")
                ],
            ]
        )
    qc = []
    for key, v in rows.items():
        qc.append(
            [
                f'<a href="{key}.json">{key}</a>',
                f"{v['match']} / {v['total']}",
                f"{v['peak']:.3f}",
                "—" if key == "ref" else f"{v['lowest_disk_ratio']:.1%}",
                "无增长" if v["swap_ok"] else "增长",
                "通过" if v["valid"] else "异常",
            ]
        )
    texts = json.loads((out / "live1.json").read_text())["runs"]
    details = "".join(
        f"""<details><summary>{name} · {len(x["ids"])} token</summary><pre>{escape(x["text"])}</pre></details>"""
        for name, x in zip(names, texts)
    )
    from extra_page import section

    extra = section(out, table) if (out / "fresh2.json").exists() else ""
    h = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>栖问 v0.32 · 在线专家预测</title><style>{css}
.rail{{position:relative}}.rail:after{{content:"";position:absolute;left:83.333%;top:-4px;height:19px;border-left:2px solid white}}
.pass,.miss{{display:inline-block;font:12px ui-monospace,monospace;padding:6px 4px;border-radius:4px;margin:1px}}
.pass{{background:#d2edcf;color:#174626}}.miss{{background:#ffdfc4;color:#873610}}
td:has(.pass),td:has(.miss){{text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 ui-monospace,monospace}}
</style><main><header><b>栖问 / 推理实验室</b><a href="../README.md">v0.32 · 实验记录 ↗</a></header>
<div class="tag">QWEN3.5-35B-A3B　/　4-BIT　/　MLX GPU</div>
<h1>在线学习能让专家提前就位吗？</h1>{extra}
<p>两轮共 10 次回答，{n} 次达到 25 token/s。按预先约定的逐题与分组标准，{"通过验收" if ok else "尚未通过验收"}。在线版与常驻参考逐个比对，含回归共 {counts:,} / {total:,} 个输出 ID 相同。</p>
<section><div class="hero"><div><small>陌生任务 · token/s</small><br><strong>{live[0]["tps"]:.2f}</strong></div>
<div><small>连续长答 · token/s</small><br><strong>{live[1]["tps"]:.2f}</strong></div></div>
{bars}<p>白线为 25 token/s。右侧为达到目标的完整 64 步窗口数。在线推理及回归峰值 {peak:.3f} GiB，机器为 128 GiB 统一内存，8 GiB 按进程峰值验收。</p></section>
<h2>01　同一批问题，三种调度策略</h2>
<p>每轮独立进程，第二轮调换策略顺序。解码速度按总步数除以总耗时，排除首字。首字取每题平均，P95 取全部单步延时的第 95 百分位。覆盖率衡量真实缺页中有多少提前发出了正确请求。</p>
{table("场景 调度 首轮 次轮 合并速度 首字秒 P95毫秒 等待毫秒/步 读取MiB/步 覆盖率", comparison)}
<h2>02　哪里掉速了？</h2>
<p>每格沿时间顺序显示连续 64 步的 token/s。橙色低于 25，绿色达到目标。合计 {data["above"]} / {data["windows"]} 格达标。每题末尾不足一格的步数计入整题速度。</p>
{table("在线任务 轮 步数 整题速度 等待毫秒/步 读取MiB/步 每64步速度", heat)}
<h2>03　预测器从真实路由里学到了什么？</h2>
<p>先预测再打分，Brier 均方误差越低越好。两轮学习轨迹相同，以下只计第一轮。箭头从冻结指向在线，净命中按命中减误读计算，未考虑每次等待的长短。</p>
{table("任务 样本 冻结误差 在线误差 预读 命中 误读 净命中", learn)}
<p>每轮有 {a["changed"]:,} 个候选的预读决定发生改变。错误预读仍占用带宽。预测器只改变加载时机，实际使用的专家由原模型选择。</p>
<h2>04　资源与回归核验</h2>
<p>ref 为全常驻质量参考，预算仅约束分页组。读取比为有解码任务中最低的系统磁盘计数与请求字节之比。ARC 子集常驻答对 {data["arc"]["resident"]} / 20，在线答对 {data["arc"]["online"]} / 20。输出一致只验证复现能力。</p>
{table("原始数据 相同ID 峰值GiB 最低读取比 首尾交换量 核验", qc)}
<h2>05　查看首轮原始回答</h2><p>保留原始截断位置。陌生题上限 160 token，长答上限 512 token。</p>{details}
<footer><a href="summary.json">审计结果</a><a href="metrics.csv">逐题 CSV</a><a href="../plan.md">验收协议</a><a href="tests.log">测试日志</a></footer></main></html>"""
    (out / "index.html").write_text(h)


if __name__ == "__main__":
    page(Path(sys.argv[1]))
