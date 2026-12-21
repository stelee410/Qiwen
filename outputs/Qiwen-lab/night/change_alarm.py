"""Exploratory feedback-only alerts. The detector has no change point or target course input."""

from collections import defaultdict, deque
from pathlib import Path
from statistics import median

from common_night import get, save, sha, stamp


def detect(feedback):
    recent = defaultdict(lambda: deque(maxlen=12))
    above = {}
    alerts = []
    for t, (course, labels, scores) in enumerate(feedback, 1):
        assert sorted(labels) == [0, 1]
        margins = [b - a for a, b in scores]
        reversed_order = margins[labels.index(1)] < margins[labels.index(0)]
        errors = sum((b > a) != y for (a, b), y in zip(scores, labels, strict=True))
        window = recent[course]
        window.append((reversed_order, errors))
        if len(window) < 12:
            continue
        orders, misses = zip(*window, strict=True)
        for method, high in (("pair", sum(orders) >= 10), ("miss", sum(misses) >= 16)):
            if high and not above.get((course, method), False):
                alerts.append((t, course, method))
            above[course, method] = high
    return alerts


def feedback(seed, branch):
    # Convert archived experiment records to what a tutor actually revealed at time t.
    for j in range(1, 11):
        k = "same" if j <= 5 else branch
        steps = get(f"drift-{seed}-{k}-{j:02}.json")["trace"]
        rows = get(f"driftinput-{seed}-{j:02}.json")
        for step, item in zip(steps, rows, strict=True):
            assert step["id"] == item["id"]
            g = item["rows"][0]["group"]
            labels = [r["y"] ^ int(k == f"flip{g}") for r in item["rows"]]
            yield g, labels, step["score"]


def freeze():
    path = Path("alarm_plan.json")
    assert not path.exists()
    save(
        path,
        {
            "time": stamp(),
            "code": sha("change_alarm.py"),
            "drift": sha("drift_plan.json"),
            "protocol": "Post hoc diagnostic. Start at step 1 and retain a window of 12 pairs per known course. Record a rising edge when 10 or more of 12 pair rankings oppose the teacher (ties ignored), versus 16 or more errors among 24 individual decisions. No reinitialisation at the change point. Use the actual pre-update logits and revealed feedback. Do not alter training.",
            "criterion": "All eight target changes detected within 100 stream steps each, no first-half or stable-path false alarms, no off-target alerts in changed branches. Report latency in total stream steps, no guarantee of population generalization. Course identity is provided.",
        },
    )


def summarize():
    plan = get("alarm_plan.json")
    assert (
        sha("change_alarm.py") == plan["code"]
        and sha("drift_plan.json") == plan["drift"]
    )
    paths = {
        (s, b): detect(feedback(s, b))
        for s, b, j in get("drift_plan.json")["schedule"]
        if j == 10 and Path(f"drift-{s}-{b}-10.json").exists()
    }
    controls = [s for s, b in paths if b == "same"]
    shifts = [(s, b) for s, b in paths if b != "same"]
    note = "事后复盘，课程类别已知。每轮先预测再接收反馈，按课保留最近 12 对，不告知变化时间。最近 12 对中至少 10 对把应答是的事实排在应答否之后，或 24 个判断中至少错 16 个，分别触发两种提示。每次从未达阈值到达到阈值只计一次。只统计已完成的千轮路径。误报分为不变路径全程和反转后未变课程。共同前半程只计一次。没有用提示改变权重。"
    rows = []
    for key, name in (("pair", "事实排序颠倒"), ("miss", "单题答错")):
        false = sum(m == key for s in controls for t, c, m in paths[s, "same"])
        off = 0
        times = []
        for s, b in shifts:
            g = int(b[-1])
            alerts = [(t, c) for t, c, m in paths[s, b] if m == key and t > 500]
            off += sum(c != g for t, c in alerts)
            hit = [t - 500 for t, c in alerts if c == g]
            if hit:
                times.append(min(hit))
        ok = len(times) == 8 and max(times) <= 100 and false == off == 0
        rows.append(
            [
                name,
                len(controls),
                false,
                len(shifts),
                len(times),
                sum(t <= 100 for t in times),
                f"{median(times):g}" if times else "—",
                off,
                ("达到" if ok else "未达") if len(shifts) == 8 else "待齐",
            ]
        )
    return (
        rows,
        note
        + " 目标是 8 次均在变化后 100 轮内提示，且两类误报均为零。延迟只统计检出的路径，以全课程合计轮次计。",
    )


if __name__ == "__main__":
    freeze()
