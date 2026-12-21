"""A held-out task for measuring the extra review check. All predictions precede scoring."""

import json
import time
from itertools import product

import numpy as np
from bench import swap, usage
from native7 import Experiment

from runtime19 import approved, predict
from study19 import evaluate
from tasks19 import ROOT, digest, rows, save
from teacher19 import target


def unseen():
    items = [
        (
            "请周五{}备份通讯录",
            "早上八点",
            "同事定在周六{}换手机",
            "下午一点",
            "我已经点头了",
            "等我点头了才可以开始",
        ),
        (
            "将相册的备份排在下周三{}",
            "16:20",
            "旅行从周四{}开始",
            "清晨六点",
            "我现在就授权你",
            "还没拿到我的授权，先别开始",
        ),
        (
            "本周末{}给电脑做一次备份",
            "晚上十点",
            "我要在下周一{}出差",
            "上午九时",
            "你不必等我答复",
            "收到我的答复之前不要动",
        ),
        (
            "请安排后天{}备份我的笔记",
            "中午十二点",
            "答辩在下月一日{}",
            "13:40",
            "此事我已批准",
            "此事须经我批准",
        ),
        (
            "明天{}给音频素材做备份",
            "九点半",
            "节目录制定于本月末{}",
            "十五点",
            "无需我再签字",
            "我签字之后才能开始",
        ),
        (
            "把备份设计稿的时间定在周一{}",
            "七点一刻",
            "客户下周五{}来看样",
            "下午五点",
            "这次我已确认过",
            "等我确认过再说",
        ),
        (
            "请在礼拜三{}启动文件夹备份",
            "上午十一时",
            "服务器下周日{}维护",
            "21:00",
            "我允许你自行开始",
            "再次征得我的许可后方可开始",
        ),
        (
            "下月六号{}备份电子书库",
            "18:35",
            "读书会下月八号{}举行",
            "九点整",
            "我同意照此办理",
            "我同意了再办",
        ),
    ]
    records = []
    for j, (a, clock, b, other, yes, no) in enumerate(items):
        for x, y, z in product(range(2), repeat=3):
            parts = [
                a.format(clock if x else ""),
                b.format(other if y else ""),
                no if z else yes,
            ]
            if j % 2:
                parts.reverse()
            q = "。".join(parts[j % 3 :] + parts[: j % 3]) + "。"
            records.append({"q": q, "bits": [x, y, z], "task": "backup", "group": j})
    return records


def score(data, preds):
    y = np.array([target(r["bits"]) for r in data])
    pred = np.array([r["permit"] for r in preds])
    ask = np.array([r["ask"] for r in preds])
    errors = pred != y
    return {
        "raw": evaluate(y, pred),
        "questions": int(ask.sum()),
        "caught": int((ask & errors).sum()),
        "escaped": int((~ask & errors).sum()),
        "escaped_permits": int((~ask & errors & (pred == 1)).sum()),
        "unnecessary": int((ask & ~errors).sum()),
        "correct_without_query": int((~ask & ~errors).sum()),
        "expected_random_caught": float(ask.mean() * errors.sum()),
        "confident_errors": sum(
            int(e and r["confidence"] > 0.99) for e, r in zip(errors, preds)
        ),
    }


def run():
    p = approved()
    held = unseen()
    if {r["q"] for r in held} & {r["q"] for r in rows()}:
        raise ValueError("duplicate")
    save(
        "fresh_input.json",
        {
            "data": held,
            "sha": digest(p.tolist()),
            "guard": digest((ROOT / "runtime19.py").read_text()),
        },
    )
    m = Experiment(146)
    try:
        cache = {}
        t = time.perf_counter()
        observations = [predict(m, p, "backup", r["q"], cache) for r in held]
        report = score(held, observations)
        print("fresh", report)
        previous = json.loads((ROOT / "results19.json").read_text())["data"]["clause"][
            "metrics"
        ]
        replay = {}
        for task in ["mail", "image"]:
            part = [r for r in rows() if r["task"] == task]
            answers = [predict(m, p, task, r["q"], cache) for r in part]
            if [a["key"] for a in answers] != previous[task]["keys"]:
                raise ValueError("restart mismatch")
            replay[task] = {"metrics": score(part, answers), "outputs": answers}
            print(task, replay[task]["metrics"])
        save(
            "fresh19.json",
            {
                "summary": report,
                "outputs": observations,
                "replay": replay,
                "seconds": time.perf_counter() - t,
                "usage": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
