"""Second transfer test, defined after the learned weights were frozen."""

import json
import time

import numpy as np
from bench import swap, usage
from lesson import dataset
from native7 import TOKENS, Experiment

from consolidate import approved, classify, nearest
from hierarchy import START, TOOLS, adapters, bank, concepts, describe
from restart import respond
from semantic import ask
from syllabus import HERE, WORK, fingerprint, syllabus


def challenge():
    blocks = [
        (
            "给连锁店的开业典礼",
            "给我俩的结婚纪念日",
            "挑一支曲子",
            "这周三",
            "早上七点",
        ),
        ("为了向投资人展示", "为了让小孙子学会", "演练一遍", "下周四", "十点半"),
        (
            "用于工地上的交接班",
            "用于我们两口子搬家",
            "给箱子贴标签",
            "本月十号",
            "十一点十分",
        ),
        ("我要主持招标答疑", "我想组织同学聚餐", "试一下麦克风", "后天", "20:45"),
        ("替出版社校样", "为我妈的自传", "查书号", "礼拜天", "上午九点整"),
        ("受雇拍广告", "给我闺女拍毕业照", "借个三脚架", "这个月最后一天", "六点一刻"),
        ("为接待外宾的公务行程", "为我家的团圆饭", "预留座位", "星期五", "中午十二点"),
        ("我以会务组成员身份", "我以新郎的哥哥身份", "写欢迎词", "下周三", "17:20"),
        ("给门店月底盘点", "给我爸搬新居", "借手推车", "明天", "九点零五分"),
        ("为这次员工团建", "为小姨的生日宴", "买气球", "礼拜四", "下午五点半"),
        ("为了剧组的有偿演出", "为了哄我家宝宝", "清洗玩偶", "下周末", "上午八时"),
        (
            "这是上班要用的工装",
            "这是给爱人买的外套",
            "修改袖口",
            "下月六号",
            "晚上七点",
        ),
    ]
    rows = []
    for i, (a, b, act, day, hour) in enumerate(blocks):
        for dom, cue in zip("AB", (a, b)):
            for timed in (False, True):
                when = day + (hour if timed else "")
                if i < 6:
                    q = f"劳驾记一笔，{cue}，我得{act}。提醒放在{when}就行。"
                else:
                    q = f"{cue}，我要{act}。约的是下个月二十号三点，提醒请放在{when}。"
                rows.append(
                    {
                        "group": i,
                        "split": "purpose" if i < 6 else "other_clock",
                        "q": q,
                        "domain": dom,
                        "timed": timed,
                        "want": TOOLS[int((dom == "A") != timed)],
                    }
                )
    return rows


def probe(m, q, head):
    probes = [ask(m, q, k) for k in (0, 1)]
    h = np.stack([z[1] for z in probes])
    raw = int(concepts([z[0] for z in probes]))
    return int(classify(head, h[0], raw)), h, raw


def run():
    head, model = approved()
    fixed = json.loads((HERE / "validation.json").read_text())["sha256"]
    prior = json.loads((HERE / "v18.json").read_text())
    if prior["sha256"] != fixed:
        raise ValueError("checkpoint mismatch")
    rows = challenge()
    known = syllabus()
    if {r["q"] for r in rows} & {r["q"] for r in known + dataset()}:
        raise ValueError("overlap")
    digest = fingerprint(rows)
    (HERE / "challenge_input.json").write_text(
        json.dumps(
            {"sha256": fixed, "digest": digest, "rows": rows},
            indent=2,
            ensure_ascii=False,
        )
    )
    with np.load(WORK / "signals.npz") as z:
        h = z["h"][:96]
    options = adapters(model)
    old = [bank(START)] * 4
    m = Experiment(146)

    def predict(q):
        start = time.perf_counter()
        key, x, raw = probe(m, q, head)
        mid = time.perf_counter()
        pair = respond(m, q, options, key)
        end = time.perf_counter()
        base = respond(m, q, old, key)
        i = int(nearest(h, list(range(96)), x[None])[0])
        return {
            "key": key,
            "raw": raw,
            "learned": pair,
            "start": base,
            "neighbor": i,
            "nearest": known[i]["want"],
            "rule": describe(model, key)["majority"],
            "semantic_s": mid - start,
            "tools_s": end - mid,
        }

    try:
        checks = []
        for i in [304, 313, 328, 351, 352, 365, 382, 399]:
            r = known[i]
            out = predict(r["q"])
            if (
                out["key"] != prior["keys"][i]
                or out["learned"]
                != prior["learned"][r["split"]]["pairs"][i - (304 if i < 352 else 352)]
            ):
                raise ValueError(("restart mismatch", i))
            checks.append(i)
        for j, r in enumerate(rows):
            out = predict(r["q"])
            target = [TOKENS[TOOLS.index(r["want"])]] * 2
            out["ok"] = {
                "start": out["start"] == target,
                "learned": out["learned"] == target,
                "nearest": out["nearest"] == r["want"],
                "rule": out["rule"] == r["want"],
                "scene": (out["key"] // 2 == int(r["domain"] == "B")),
                "time": (out["key"] % 2 == int(not r["timed"])),
            }
            r.update(out)
            if j % 8 == 7:
                print(j + 1)
        stats = {}
        for split in ("purpose", "other_clock", "all"):
            part = [r for r in rows if split == "all" or r["split"] == split]
            stats[split] = {k: sum(r["ok"][k] for r in part) for k in part[0]["ok"]}
            stats[split]["all_four"] = {
                k: sum(
                    all(r["ok"][k] for r in part[i : i + 4])
                    for i in range(0, len(part), 4)
                )
                for k in ("start", "nearest", "learned")
            }
        print(stats)
        result = {
            "sha256": fixed,
            "digest": digest,
            "checks": checks,
            "usage": usage(),
            "swap": swap(),
            "stats": stats,
            "rows": rows,
        }
        (HERE / "challenge.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
