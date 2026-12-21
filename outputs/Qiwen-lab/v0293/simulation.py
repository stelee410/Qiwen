"""Only the simulated environment and grader know what an observation means."""

from itertools import permutations
import random
from io292 import read
from inventory import OLD, SEEN, HIST, TUTOR, NEW, listed
from contextlib import chdir

with chdir(OLD):
    from worlds import truth, PEOPLE, probes
    from active import assess
    from study import grade
from network import parse

NAMES = [f"老{p}" for p in PEOPLE]


def demonstration():
    rng = random.Random(29301)
    lessons = {**listed(SEEN, 0, 3), **listed(TUTOR)}
    data = []
    for text in sorted(lessons):
        trials = []
        for action, follow in [
            ("A", "实物改由{}临时保管。"),
            ("B", "产权改归{}，实物原地保管。"),
        ]:
            a, b, c, d = rng.sample(NAMES, 4)
            result = truth([a, b], [(lessons[text], c, 0), (action, d, 0)])
            trials.append(
                dict(
                    people=[a, b, c, d],
                    events=[text.replace("小林", c), follow.format(d)],
                    final=result,
                )
            )
        data.append(dict(text=text, trials=trials))
    return data


def history():
    return {
        g: (r["bank"], r["keys"])
        for g, r in read(OLD / "additional/details.json").items()
    }


def fresh(length, lex):
    rng = random.Random(29310 + length)
    b = []
    keys = []
    items = "口琴 木匣 相机 石印 油灯 地球仪 收音机 砝码 怀炉 瓷瓶 风筝 双筒镜".split()
    paths2 = ["EB", "DA", "AB", "CB", "AE", "BE", "CA", "DB", "BA", "EA", "AA", "BB"]
    for i, item in enumerate(items):
        names = rng.sample(["小" + p for p in PEOPLE], 6)
        start = names[:2]
        trips = rng.sample([0, 1], 2)
        if length == 2:
            paths = [
                [
                    (op, names[2 + 2 * j + r], rng.randrange(4))
                    for r, op in enumerate(paths2[(i + 6 * j) % 12])
                ]
                for j in range(2)
            ]
        else:
            ops = [
                "ABDE",
                "BBAE",
                "BDBE",
                "CAEB",
                "ABAE",
                "CDBA",
                "ABDE",
                "BEBE",
                "BCDA",
                "DBAA",
                "ACBE",
                "BDAB",
            ][i]
            steps = [(k, names[2 + j], rng.randrange(4)) for j, k in enumerate(ops)]
            valid = [
                p
                for p in permutations(steps)
                if len(set(truth(start, p))) == 2
                and all(
                    len(set(truth(start, p[:j]))) == 2
                    for j, v in enumerate(p)
                    if v[0] == "D"
                )
            ]
            paths = rng.choice(
                [
                    (x, y)
                    for x in valid
                    for y in valid
                    if x[-1] == y[-1] and truth(start, x) != truth(start, y)
                ]
            )
        for j, path in enumerate(paths):
            goal = truth(start, path)
            assert goal[0] != goal[1] and (not j or goal != keys[-1]["goal"])
            events = [lex[op][v].replace("{人}", p) for op, p, v in path]
            assert all(
                parse(s)[1] == p for s, (_, p, _) in zip(events, path, strict=True)
            )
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


def packs():
    return {
        **history(),
        **{g + str(n): fresh(n, lex) for g, lex in NEW.items() for n in (2, 4)},
    }


def groups():
    return {
        "anchors": listed(SEEN, 0, 3),
        "tutorial": listed(TUTOR),
        "previous": {**listed(SEEN, 3), **listed(HIST)},
        **{name: listed(t) for name, t in NEW.items()},
    }
