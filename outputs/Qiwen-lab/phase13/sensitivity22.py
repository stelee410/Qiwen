"""Post-hoc paired sensitivity. Lock examples, vary only question. Do not update the checkpoint."""

import json
import statistics

from capture22 import read
from dataset22 import ROOT, digest
from plastic22 import ZERO, Brain, metrics, restore, save

ALT = [
    [
        "按我平时的习惯，我会把它放入自己的长期素材库吗",
        "按我平时的习惯，我会把它安排在每天清晨吗",
        "按我平时的习惯，这件事会由我亲自做吗",
        "按我平时的习惯，这条消息应当打断我现在的工作吗",
    ],
    [
        "换成是我，这个版本我要存档留作以后的素材吗",
        "我会把一天中刚醒来的那段时间留给这件事吗",
        "依我平常的分工方式，我会选择亲自上手吗",
        "我希望眼下就停下来处理这条通知吗",
    ],
]


def main():
    rows = read()
    info = json.loads((ROOT / "manifest.json").read_text())
    a = restore(
        ROOT / "consolidated.npz", info["checksum"], digest(rows), info["selected"]
    )
    m = Brain()
    try:
        trials = []
        for qset in ALT:
            sub = [dict(row, question=qset[row["group"]]) for row in rows["transfer"]]
            out = {"questions": qset}
            for arm, weights in [("A", ZERO), ("C", a)]:
                m.use(weights)
                out[arm] = metrics(sub, m.full(sub))
            print([out[k]["hits"] for k in ("A", "C")])
            trials.append(out)
        speed = []
        for name in "ACACACACAC":
            m.use(a if name == "C" else ZERO)
            speed.append(dict(arm=name, **m.speed()))
        print(
            "same text",
            len({z["text"] for z in speed}),
            "warm medians",
            [
                statistics.median(s["tps"] for s in speed[2:] if s["arm"] == k)
                for k in "AC"
            ],
        )
        save(
            ROOT / "sensitivity.json",
            {"checksum": info["checksum"], "trials": trials, "speed": speed},
        )
    finally:
        m.close()


if __name__ == "__main__":
    main()
