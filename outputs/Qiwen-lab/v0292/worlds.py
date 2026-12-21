"""Synthetic environment. This file alone implements the ground truth dynamics."""

from itertools import permutations
import random
from io292 import read

VOC = read("language.json")
SEEN = "AD CA BC DB ED AE BA CB DE EC".split()
KNOWN = "CA DB AE BA CB".split()
UNSEEN = "AB BE EB EA AA DA".split()
TYPES = ("familiar", "wording", "pair", "order", "joint")
ITEMS = "铜镜 折扇 算盘 玉笛 怀表 胶片 茶壶 笔筒 画册 木雕 徽章 砚台".split()
PEOPLE = (
    "沈陆程宋郑何秦叶许周冯罗徐谢吴姚朱陈唐高孟曹杜常金丁潘马董田梁胡莫刘苏韩贺费易夏"
)


def truth(initial, steps):
    owner, keeper = initial
    for op, p, _ in steps:
        if op in "BC":
            owner = p
        if op in "AC":
            keeper = p
        if op == "D":
            keeper = owner
    return [owner, keeper]


def render(start, steps):
    return dict(
        start=list(start), events=[VOC[k][v].replace("{人}", p) for k, p, v in steps]
    )


def teaching():
    rng = random.Random(2920)
    examples = []
    for ops in SEEN:
        for h in range(3):
            a, b, c, d = rng.sample(["老" + n for n in PEOPLE], 4)
            steps = [(ops[0], c, h), (ops[1], d, (h + 1) % 3)]
            examples.append([render([a, b], steps), truth([a, b], steps)])
    rng.shuffle(examples)
    return examples


def build(kind):
    assert kind in TYPES
    # Matched pairs of surface variants use identical worlds and differ only in wording.
    long = kind in ("order", "joint")
    rng = random.Random(2922 if long else 2921)
    shift = 3 if kind in ("wording", "joint") else 0
    bank = []
    keys = []
    for i, item in enumerate(ITEMS):
        names = rng.sample(["小" + n for n in PEOPLE], 6)
        start = names[:2]
        trip = rng.sample(range(2), 2)
        if not long:
            choices = KNOWN if kind != "pair" else UNSEEN
            paths = []
            for j in range(2):
                op = choices[(i * 2 + j) % len(choices)]
                steps = [
                    (k, names[2 + 2 * j + t], shift + rng.randrange(3))
                    for t, k in enumerate(op)
                ]
                paths.append(steps)
        else:
            ops = ["ABDE", "ABAE", "BCDA", "BDBE", "CAEB", "CDBA"][i % 6]
            steps = [
                (k, names[2 + t], shift + rng.randrange(3)) for t, k in enumerate(ops)
            ]
            options = list(permutations(steps))
            options = [
                p
                for p in options
                if len(set(truth(start, p))) == 2
                and all(
                    len(set(truth(start, p[:i]))) == 2
                    for i, s in enumerate(p)
                    if s[0] == "D"
                )
            ]
            # Same last event within a pair; at least one earlier change must matter.
            candidates = [
                (a, b)
                for a in options
                for b in options
                if a[-1] == b[-1] and truth(start, a) != truth(start, b)
            ]
            paths = rng.choice(candidates)
        goals = [truth(start, p) for p in paths]
        assert all(a != b for a, b in goals) and goals[0] != goals[1]
        for j, path in enumerate(paths):
            ctx = ["甲乙丙丁"[i % 4], "一二三"[(i // 4 + trip[j]) % 3]]
            bank.append(dict(**render(start, path), ctx=ctx, item=item))
            keys.append(dict(goal=goals[j], ops="".join(x[0] for x in path)))
    assert all(sum(s["ctx"] == w["ctx"] for s in bank) == 2 for w in bank)
    return bank, keys


def probes(bank, keys):
    for i, (world, key) in enumerate(zip(bank, keys, strict=True)):
        a, b = key["goal"]
        unused = next(p for p in world["start"] if p not in [a, b])
        ctx = world["ctx"]
        for name, people, obs, src in [
            ("true", [a, b], ctx, "local"),
            ("reverse", [b, a], ctx, "local"),
            ("swapped", [a, b], bank[i ^ 1]["ctx"], "local"),
            ("one_wrong", [a, unused] if i % 2 else [unused, b], ctx, "local"),
            ("partial", [a, b], [ctx[0], None], "local"),
            ("external", [a, b], ctx, "cloud"),
        ]:
            yield i, name, dict(item=world["item"], people=people, ctx=obs, source=src)


def sentence(w):
    a, b = w["start"]
    return f"起初{w['item']}属于{a}，由{b}保管。" + "".join(w["events"])


def claim(q):
    a, b = q["people"]
    return f"最后{q['item']}属于{a}，由{b}保管。"
