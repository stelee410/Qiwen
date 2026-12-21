"""Force both budget fallback and fail-closed on actual 9B subprocesses."""

import sys

from live import APP, save

sys.path.insert(0, str(APP))
from local_runtime import LocalRuntime


def run(budget):
    rt = LocalRuntime(budget)
    rows = []
    try:
        for i in range(12):
            q = f"批次 {i}。" + "请核对数量。" * 15 + f"只输出编号 {130 + i}。"
            try:
                text, _, _ = rt.generate(
                    [dict(role="user", content=q)],
                    20,
                    None,
                    False,
                    lambda: None,
                    lambda s: None,
                )
            except RuntimeError:
                if not rt.blocked:
                    raise
                text = None
            rows.append(dict(output=text, **rt.snapshot()))
            print(rows[-1], flush=True)
            if rt.blocked or (rt.cold and len(rows) > 2):
                break
        return rows
    finally:
        rt.close()


if __name__ == "__main__":
    data = {str(n): run(n) for n in [6250, 5000]}
    save("pressure.json", data)
    assert data["6250"][-1]["mode"] == "无缓存" and data["6250"][-1]["starts"] == 2
    assert all(str(i + 130) in r["output"] for i, r in enumerate(data["6250"]))
    assert data["5000"][-1]["mode"] == "内存不足" and data["5000"][-1]["starts"] == 2
