"""Break a training correlation by inserting a clock drawn from another observed clause."""

import json
import re

import numpy as np
from native7 import Experiment

from data19 import get
from learner19 import Pool, belief, choose, explain, state
from roles19 import cfg, clause_scores, parse, representations
from tasks19 import WORK, digest, rows, save

CLOCK = re.compile(r"(?:早上|下午|晚上)?(?:[零一二三四五六七八九十]+点|\d{1,2}:\d{2})")


def generate(text, roles):
    # Learn where a clock can go by aligning two observed phrases. Insert another
    # observed value into the same slot. Only the inserted substring changes.
    result = []
    seen = set(text)
    for j, obs in enumerate(roles):
        for axis, old in enumerate(obs["roles"][:2]):
            examples = [r["roles"][axis] for r in roles]
            for sample in examples:
                m = CLOCK.search(sample)
                if m is None or CLOCK.sub("", sample) != old:
                    continue
                for donor in examples:
                    t = CLOCK.search(donor)
                    if t is None or t.group() == m.group():
                        continue
                    new = sample[: m.start()] + t.group() + sample[m.end() :]
                    q = text[j].replace(old, new, 1)
                    if q not in seen:
                        seen.add(q)
                        result.append(
                            {
                                "task": "remind",
                                "q": q,
                                "parent": j,
                                "axis": axis,
                                "insert": t.group(),
                            }
                        )
    return result


def build(refresh=False):
    data = get("pool")[0]
    observed = [0, 1, 6, 7, 8, 9, 14, 15]
    inputs = [{"task": "remind", "q": data[i]["q"]} for i in observed]
    text = [r["q"] for r in inputs]
    raw = representations(inputs)
    generated = generate(text, raw)
    key = digest([cfg(), generated])
    cache = WORK / "inventions.json"
    if refresh:
        m = Experiment(146)
        scores = {}
        try:
            for row in generated:
                for phrase in row["q"].strip("。").split("。"):
                    if phrase not in scores:
                        scores[phrase] = clause_scores(m, "remind", phrase)
        finally:
            m.close()
        cache.write_text(json.dumps({"key": key, "scores": scores}, ensure_ascii=False))
    stored = json.loads(cache.read_text())
    if stored["key"] != key:
        raise ValueError("stale generated question cache")
    keys = [r["key"] for r in raw]
    valid = []
    for row in generated:
        obs = parse("remind", row["q"], lambda task, q: stored["scores"][q])
        if (keys[row["parent"]] ^ obs["key"]) == [4, 2][row["axis"]]:
            valid.append(row)
            text.append(row["q"])
            keys.append(obs["key"])
    links = np.zeros((len(text), len(text)), bool)
    for i, r in enumerate(valid, start=len(observed)):
        links[i, r["parent"]] = links[r["parent"], i] = True
    return (
        Pool(tuple(text), np.array(keys), np.zeros(len(keys)), links),
        observed,
        valid,
    )


def next_question(pool, hist):
    return choose(pool, hist, list(range(len(pool.text))))


def run():
    from study19 import evaluate, features
    from teacher19 import target

    pool, observed, gen = build(True)
    data = rows()
    bits = [data[i]["bits"] for i in observed]
    if not all(target(b) == target(b, "swapped") for b in bits):
        raise ValueError("not confounded")
    for r in gen:
        b = bits[r["parent"]].copy()
        if b[r["axis"]] or r["q"].replace(r["insert"], "", 1) != pool.text[r["parent"]]:
            raise ValueError("invalid intervention")
        b[r["axis"]] = 1
        bits.append(b)
    if set(pool.text[len(observed) :]) & {x["q"] for x in data}:
        raise ValueError("not novel")
    hold = [features(task, "clause") for task in ("mail", "image")]
    keys = np.concatenate([z["keys"] for z in hold])
    truth = np.concatenate([z["bits"] for z in hold])
    worlds = {}
    for name in ("default", "swapped"):
        y = [target(b, name) for b in truth]
        hist = [(i, target(bits[i], name)) for i in range(len(observed))]
        steps = []
        for n in range(5):
            p = state(pool, hist)
            q = next_question(pool, hist)
            if q is None:
                break
            i = q["i"]
            parent = gen[i - len(observed)]["parent"]
            steps.append(
                {
                    "n": n,
                    "rule": explain(p),
                    "metrics": evaluate(y, belief(p)[keys] > 0.5),
                    "question": pool.text[i],
                    "original": pool.text[parent],
                    "query": q,
                    "feedback": target(bits[i], name),
                }
            )
            hist.append((i, target(bits[i], name)))
        worlds[name] = steps
        print(
            name,
            [
                (
                    s["metrics"]["hits"],
                    s["metrics"]["balanced"],
                    s["query"]["axis"],
                    s["feedback"],
                )
                for s in steps
            ],
        )
    result = {
        "novel": len(gen),
        "observed": [pool.text[i] for i in range(len(observed))],
        "common_answers": [target(b) for b in bits[: len(observed)]],
        "worlds": worlds,
    }
    save("confound19.json", result)


if __name__ == "__main__":
    run()
