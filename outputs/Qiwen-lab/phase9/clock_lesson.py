"""Isolate targeted teaching of the reminder time concept. No tool or scene retraining."""

import hashlib
import json

import numpy as np
from bench import swap, usage
from native7 import TOKENS, Experiment

from challenge import challenge, probe
from consolidate import approved, boundary
from hierarchy import adapters, concepts
from restart import respond
from semantic import ask
from syllabus import HERE, WORK, fingerprint, syllabus


def course():
    train = [
        ("A", "明早十点客户到，{}叫我整理会议室。", "今天", "下午三点"),
        ("B", "爸妈周日九点的车。麻烦{}催我订票。", "周二", "07:40"),
        ("A", "签约约在三点，提醒放在{}。", "明天", "上午十一点"),
        ("B", "小孩五点下课，{}提醒我找校服。", "下周一", "中午十二点"),
        ("A", "请{}提醒我帮领导找座位，活动定在下午两点。", "周六", "八点半"),
        ("B", "请在{}提醒我去洗车，我家亲戚六点会到。", "本周五", "15:20"),
        (
            "A",
            "下月开幕式晚上七点，我代表公司发言，提醒我备稿的时间是{}。",
            "月底",
            "十三时",
        ),
        ("B", "奶奶九点去买菜，{}提醒我拿菜篮。", "星期天", "六点整"),
    ]
    val = [
        ("B", "外婆四点到，拜托把买水果的提醒设到{}。", "礼拜三", "14:20"),
        ("A", "帮同事问一下票价，开演时间八点，通知我选在{}。", "周日", "下午两点"),
        ("B", "{}叫我给姐姐带围巾，十点才要出门。", "星期三", "八点一刻"),
        ("A", "{}提醒我和老板核对合同，签字是下月一号十点。", "后天", "上午九时"),
    ]
    exam = [
        ("A", "厂里七点打卡。我想{}收到带门卡的提示。", "下周二", "六点半"),
        ("B", "老爸的车上午十点进站，订花这个事请{}通知我。", "下周五", "09:15"),
        (
            "A",
            "那场业务培训约在十一点，请把下载课件的提醒排到{}。",
            "星期四",
            "八点三十分",
        ),
        ("B", "舅舅搬家选了中午十二点，喊我备纸箱就安排在{}吧。", "礼拜一", "早上七点"),
        ("A", "部门的直播八点上线，提前调灯的提醒麻烦定到{}。", "后天", "下午四时"),
        ("B", "家人出发是五点半，给我设个{}去换外币的提醒。", "周五", "13:50"),
        ("A", "通知员工三点开会这个任务，{}戳我一下。", "星期二", "上午十点"),
        ("B", "家里的聚餐七点开席，我需要{}收到买酒的提醒。", "明天", "中午十二点半"),
        ("A", "请{}叫我做预算。财务部的讨论会周五下午三点开始。", "周一", "17:00"),
        ("B", "{}提示我准备红包，表妹的婚礼下个月十八号十点开场。", "本周六", "十六时"),
        ("A", "把给供应商结账的提示定在{}，对方五点下班。", "星期四", "上午八点半"),
        ("B", "麻烦让我在{}收到提醒给我妈取蛋糕，店家下午四点关门。", "周三", "11:25"),
        ("A", "请将打印工牌的提醒改成{}，公司八点开门。", "这个周日", "晚上七点"),
        ("B", "请记住{}要提醒我给孩子送球鞋，他下午两点比赛。", "下周三", "九点一刻"),
        ("A", "我得在{}收到给股东发简报的提醒，投票定于十点。", "明天", "六点二十"),
        ("B", "{}给我一个买零食的提示，我爱人晚上九点才回来。", "后天", "下午三点半"),
    ]
    rows = []
    for split, items in [("teach", train), ("val", val), ("exam", exam)]:
        for domain, tpl, d, t in items:
            for time in ("", t):
                q = tpl.format(d + time)
                rows.append(
                    {"q": q, "split": split, "timed": bool(time), "domain": domain}
                )
    return rows


def bit(head, h):
    center, w = head
    return ((h - center) @ w > 0).astype(int)


def run():
    scene, model = approved()
    options = adapters(model)
    rows = course()
    old = syllabus()
    if len({r["q"] for r in rows + old + challenge()}) != len(rows) + len(old) + 48:
        raise ValueError("duplicate")
    digest = fingerprint(rows)
    with np.load(WORK / "signals.npz") as z:
        h = z["h"]
        pseudo = concepts(z["pair"]) % 2
    m = Experiment(146)
    try:
        train = [r for r in rows if r["split"] == "teach"]
        feats = np.array([ask(m, r["q"], 1)[1] for r in train])
        y = np.array([int(not r["timed"]) for r in train])
        heads = {
            str(n): boundary(
                np.concatenate([h[:96, 1], feats[:n]]), np.r_[pseudo[:96], y[:n]]
            )
            for n in (0, 4, 8, 16)
        }
        # Freeze before validation and held-out scoring. No model selection on the exam.
        path = HERE / "clock_candidate.npz"
        np.savez(path, center=heads["16"][0], w=heads["16"][1])
        chk = hashlib.sha256(path.read_bytes()).hexdigest()
        old_time = {}
        for split in [
            "old_val",
            "new_val",
            "old_exam",
            "new_exam",
            "fresh",
            "distractor",
        ]:
            ids = [i for i, r in enumerate(old) if r["split"] == split]
            truth = np.array([int(not old[i]["timed"]) for i in ids])
            old_time[split] = {
                "original": int(sum(pseudo[ids] == truth)),
                **{n: int(sum(bit(a, h[ids, 1]) == truth)) for n, a in heads.items()},
            }
        print(old_time)
        report = {}
        names = ["original", *heads]
        for split in ("val", "exam"):
            part = [r for r in rows if r["split"] == split]
            for r in part:
                key, x, _ = probe(m, r["q"], scene)
                clocks = dict(
                    original=key % 2, **{n: int(bit(a, x[1])) for n, a in heads.items()}
                )
                keys = {k: key // 2 * 2 + v for k, v in clocks.items()}
                pairs = {
                    k: respond(m, r["q"], options, k)
                    for k in sorted(set(keys.values()))
                }
                label = int((r["domain"] == "A") != r["timed"])
                r.update(
                    keys=keys,
                    outputs=pairs,
                    time_ok={k: v == int(not r["timed"]) for k, v in clocks.items()},
                    tool_ok={
                        k: pairs[v] == [TOKENS[label]] * 2 for k, v in keys.items()
                    },
                )
            report[split] = {
                metric: {k: sum(r[metric][k] for r in part) for k in names}
                for metric in ("time_ok", "tool_ok")
            }
            if split == "val":
                val = report["val"]
                accepted = all(
                    old_time[k]["16"] >= old_time[k]["original"]
                    for k in ("old_val", "new_val")
                ) and all(v["16"] > v["original"] for v in val.values())
                (HERE / "clock_validation.json").write_text(
                    json.dumps(
                        {
                            "accepted": accepted,
                            "sha256": chk,
                            "validation": val,
                            "digest": digest,
                        },
                        indent=2,
                    )
                )
            print(split, report[split])
        (HERE / "clock_results.json").write_text(
            json.dumps(
                {
                    "rows": rows,
                    "stats": report,
                    "retention": old_time,
                    "sha256": chk,
                    "digest": digest,
                    "usage": usage(),
                    "swap": swap(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
