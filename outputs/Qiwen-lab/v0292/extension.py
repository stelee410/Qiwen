"""Second, independent simulated evaluation environment; creates answers only for scoring and requested teaching."""

from itertools import permutations
import random
from worlds import VOC, PEOPLE, truth
from io292 import read
from network import parse

LEX = read("unseen.json")
NEW = ("long_seen", "new_pair", "new_long")


def answer(w):
    lookup = {s.replace("{人}", "小林"): k for k, vs in VOC.items() for s in vs[:3]}
    path = [(lookup[t], p, 0) for t, p in map(parse, w["events"])]
    return [w, truth(w["start"], path)]


def additional(g):
    assert g in NEW
    words = VOC if g == "long_seen" else LEX
    long = g != "new_pair"
    rng = random.Random(29240 if long else 29241)
    b = []
    keys = []
    for i, item in enumerate(
        "腰鼓 剪刀 刻刀 围棋 雨伞 量尺 卡带 银环 香炉 面具 背包 水壶".split()
    ):
        people = rng.sample(["小" + n for n in PEOPLE], 6)
        start = people[:2]
        if long:
            ops = ["BADE", "BEBE", "ACBE", "ADAB", "BBAE", "AABE"][i % 6]
            steps = [(k, people[2 + j], rng.randrange(3)) for j, k in enumerate(ops)]
            opts = [
                x
                for x in permutations(steps)
                if len(set(truth(start, x))) == 2
                and all(
                    len(set(truth(start, x[:j]))) == 2
                    for j, v in enumerate(x)
                    if v[0] == "D"
                )
            ]
            paths = rng.choice(
                [
                    (x, y)
                    for x in opts
                    for y in opts
                    if x[-1] == y[-1] and truth(start, x) != truth(start, y)
                ]
            )
        else:
            combos = ["BE", "EB", "AA", "AB", "EA", "DA"]
            paths = [
                [
                    (op, people[2 + 2 * j + h], rng.randrange(3))
                    for h, op in enumerate(combos[(2 * i + j) % 6])
                ]
                for j in range(2)
            ]
        trips = rng.sample([0, 1], 2)
        for j, path in enumerate(paths):
            goal = truth(start, path)
            assert goal[0] != goal[1] and (not j or goal != keys[-1]["goal"])
            events = [words[op][v].replace("{人}", p) for op, p, v in path]
            b.append(
                dict(
                    start=start,
                    events=events,
                    item=item,
                    ctx=["甲乙丙丁"[i % 4], "一二三"[(i // 4 + trips[j]) % 3]],
                )
            )
            keys.append(dict(goal=goal, ops="".join(x[0] for x in path)))
    return b, keys
