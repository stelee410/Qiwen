"""Run the interactive 4B path in isolation. Compare literal arguments, including time."""

import json
import tempfile
from pathlib import Path
from collections import Counter

from samples import unseen, training
from study import Study


def additional():
    rows = []
    for action, day, time, frame in [
        ("整理相册", "本周五", "上午八点", "到{d}记得叫我{a}。"),
        ("核对发票", "下周三", "20:15", "{a}的事，请{d}提醒一下。"),
        ("打印讲义", "周四", "下午两点半", "{d}要{a}，麻烦提示我。"),
        ("取行李", "大后天", "十点", "{d}别忘记提醒我{a}。"),
        ("领取门卡", "星期天", "上午九点一刻", "请{d}提醒下我{a}。"),
        ("寄包裹", "明天", "12:45", "请帮我设置一个提醒，{d}{a}。"),
        ("联系琴师", "周一", "下午一点", "到{d}记得叫我{a}。"),
        ("打扫车库", "周二", "11:30", "{a}的事，请{d}提醒一下。"),
        ("检查雨棚", "下周六", "八点", "{d}{a}，记得通知我。"),
        ("清点钥匙", "今天", "下午三点", "请在{d}提醒我{a}。"),
    ]:
        for t in ("", time):
            rows.append(
                dict(
                    q=frame.format(d=day + t, a=action),
                    day=day,
                    action=action,
                    time=t,
                    want="add_event" if t else "add_task",
                )
            )
    assert (
        len(
            {r["q"] for r in rows}
            - {q for _, q, _ in training()}
            - {r["q"] for r in unseen()}
        )
        == 20
    )
    return rows


def verdict(t, r):
    if "失败" in r["status"]:
        raise RuntimeError(r)
    if "names" not in r:
        return "filtered"
    a, b = r["names"]
    if not a or a != b:
        return "abstained"
    if a != t["want"]:
        return "wrong_tool"
    if r.get("args") != {k: t[k] for k in ("action", "day", "time")}:
        return "wrong_args"
    if r["status"] != "仅预览":
        return "review"
    return "exact"


def run():
    data = {}
    with tempfile.TemporaryDirectory() as td:
        s = Study(td)
        try:
            s.action("choose", dict(name="n64"))
            for label, tasks in [("replay", unseen()), ("extra", additional())]:
                rows = []
                for t in tasks:
                    s.action("preview", dict(text=t["q"]))
                    with s.cv:
                        assert s.cv.wait_for(lambda: not s.busy, timeout=90)
                    r = s.state()["result"]
                    rows.append(dict(expected=t, actual=r, verdict=verdict(t, r)))
                    print(label, len(rows), rows[-1]["verdict"], r, flush=True)
                data[label] = dict(
                    results=rows, summary=Counter(row["verdict"] for row in rows)
                )
            data["runtime"] = s.rt.snapshot()
        finally:
            s.shutdown()
    Path("pipeline.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    for k in ["replay", "extra"]:
        print(k, data[k]["summary"])


if __name__ == "__main__":
    run()
