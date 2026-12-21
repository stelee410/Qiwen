"""Small, evidence-linked reading guide for the night report and offline dashboard."""

from pathlib import Path

from common_night import get


def highlights(capacity, decode, comparison, online, stable, interventions, route):
    result = []

    def item(anchor, title, text):
        result.append([anchor, title, text])

    if capacity:
        low, mid, high = capacity
        agree = all(
            r[5] == f"{64 * r[1]}/{64 * r[1]}" and r[6] == f"{112 * r[1]}/{112 * r[1]}"
            for r in capacity
        )
        outcome = (
            "每步分数、增量哈希和终点分数均一致" if agree else "部分步骤或终点未能复现"
        )
        item(
            "budget",
            "35B 低内存学习",
            f"固定每批 7 个 token，{mid[1]} 组中三档缓存{outcome}。56、86、128 槽的进程峰值分别为 {low[2]}、{mid[2]}、{high[2]} GiB，学 64 对的中位耗时分别为 {low[4]}、{mid[4]}、{high[4]} 秒。",
        )
    speeds = {r[0]: r for r in decode}
    if all(k in speeds for k in ("4B 更新", "35B · 86 槽 更新", "35B · 128 槽 更新")):
        item(
            "speed",
            "单路短文本生成",
            f"加载增量后，4B 为 {speeds['4B 更新'][5]} token/s，35B 在 86 槽为 {speeds['35B · 86 槽 更新'][5]} token/s，128 槽为 {speeds['35B · 128 槽 更新'][5]} token/s。每题最多 96 个 token，长对话尚待验证。",
        )
    if online:
        runs = [get(p) for p in Path().glob("onlinecheck-*.json")]
        count = 0
        for r in runs:
            a, b = (get(f"online-{r['seed']}-{j}.json") for j in (0, 1))
            count += int(
                a["factory"] == b["factory"]
                and r["restored"]
                and r["exact"]
                and r["same_steps"]
                and r["results"]["resumed"] == r["results"]["continuous"]
            )
        item(
            "resume",
            "重启与成长",
            f"{count}/{len(runs)} 组在冷启动时复现出厂分数，只恢复 512 KiB 专家增量后，续学与连续学习逐步一致。正反混教的陌生题为 {online[-2][4]}/64，出厂为 {online[0][4]}/64。连续学习能复现，尚未看到稳定的跨问法提升。",
        )
    if stable and stable[-1][0] == 1000:
        a, b = stable[0], stable[-1]
        item(
            "transfer",
            "千轮纯权重续学",
            f"偏好不变的 {b[1]} 种完整题序中，32 条未教过的事实沿用课堂问法时，从 {a[2]} 到 {b[2]} 道。换一种问法时，从 {a[3]} 到 {b[3]} 道。原先答对的旧题有 {b[5]} 转错。",
        )
    if interventions and interventions[-1][0] == 1000:
        r = interventions[-1]
        item(
            "shift",
            "偏好改动的代价",
            f"第 500 轮以后只反转一门课，千轮终点已有 {r[1]}/8 组配对。目标课换问法平均变化 {r[5]} 道，满分 8 道。其他课换问法和旧能力原对现错率分别为 {r[8]} 和 {r[9]}，对照为同轮次原偏好路径。",
        )
    if route:
        a, b = route[1], route[-1]
        item(
            "gate",
            "选择性使用增量",
            f"新增题组的 {b[1]}/8 组离线复核中，全用新权重和按反馈选用新权重的换问法分差分别为 {a[6]}、{b[6]} 道，最坏误伤率分别为 {a[8]}、{b[8]}。需同时看目标收益和旧题损失。",
        )
    if comparison:
        small, large = comparison[1], comparison[2]
        item(
            "blind",
            "小模型能否替代大模型",
            f"同一套合成盲测重复抽样 {small[1]} 次，受教 4B 为 {small[2]}/64，出厂 35B 为 {large[2]}/64。4B 原先答对的旧题中有 {small[5]} 转错。仅凭这套二选一题无法认定两款模型能力相当。",
        )
    return result
