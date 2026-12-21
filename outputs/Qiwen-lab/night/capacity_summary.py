"""Only compare complete three-capacity blocks, using original scores and weight digests."""

from pathlib import Path
from statistics import median

from common_night import get, sha


def compare(row, ref):
    a, b = row["trace"], ref["trace"]
    assert [v["id"] for v in a] == [v["id"] for v in b]
    steps = sum(
        x["hash"] == y["hash"] and x["score"] == y["score"]
        for x, y in zip(a, b, strict=True)
    )
    exact = sum(
        x == y
        for k in ("novel", "guard")
        for x, y in zip(
            row["results"][k]["scores"], ref["results"][k]["scores"], strict=True
        )
    )
    return steps, exact


def summarize():
    plan = get("capacity_plan.json")
    runs = {}
    for seed, slots in plan["schedule"]:
        p = Path(f"capacity-{seed}-{slots}.json")
        if p.exists():
            row = get(p)
            assert row["plan"] == sha("capacity_plan.json") and row["chunk"] == 7
            runs.setdefault(seed, {})[slots] = row
    complete = [s for s in runs if len(runs[s]) == 3]
    note = f"已完成 {sum(len(x) for x in runs.values())}/9 个进程。仅汇总三档齐全的组。每次从零连续学习 64 对，固定每批预填充 7 个 token，按组轮换容量顺序。耗时取教学中位数，不含预热和测试。峰值取进程最高物理占用，含完整推理测试。以同组 128 槽为参照，逐步核对教学原始分数和增量哈希，终点核对 112 道题的原始分数。"
    if not complete:
        return [], note
    rows = []
    for slots in (56, 86, 128):
        records = [runs[s][slots] for s in complete]
        pairs = [compare(runs[s][slots], runs[s][128]) for s in complete]
        steps, exact = [sum(c) for c in zip(*pairs, strict=True)]
        n = len(records)
        peaks = [r["memory"]["peak_physical"] / 2**30 for r in records]
        rows.append(
            [
                slots,
                n,
                f"{max(peaks):.2f}",
                f"{sum(x < 8 for x in peaks)}/{n}",
                f"{median(r['seconds'] for r in records):.1f}",
                f"{steps}/{64 * n}",
                f"{exact}/{112 * n}",
            ]
        )
    chunk = []
    changed = []
    for s in complete:
        prev = get(f"onlinecheck-{s}.json")
        changed.append(
            sum(
                a != b
                for k in ("novel", "guard")
                for a, b in zip(
                    runs[s][128]["results"][k]["pred"],
                    prev["results"]["continuous"][k]["pred"],
                    strict=True,
                )
            )
        )
        chunk.append(
            compare(
                runs[s][128],
                {"trace": prev["continuous"], "results": prev["results"]["continuous"]},
            )
        )
    steps, exact = [sum(c) for c in zip(*chunk, strict=True)]
    note += f" 同为 128 槽时，与此前每批 16 个 token 的连续学习相比，有 {steps}/{64 * n} 步、{exact}/{112 * n} 道原始分数核对一致。最终二选一判断有 {sum(changed)}/{112 * n} 道不同。"
    return rows, note
