"""Offline audit. Use the directory containing the experiment outputs as cwd."""

import hashlib
import json
from pathlib import Path

from dataset import cases, eligible, holdout, new_cases, train_cases

times = {
    "上午十点": "10:00",
    "下午四点": "16:00",
    "晚上八点": "20:00",
    "上午七点": "07:00",
    "早上九点半": "09:30",
    "19点": "19:00",
    "上午八点": "08:00",
    "下午五点": "17:00",
    "中午十二点": "12:00",
    "早上六点半": "06:30",
    "18点": "18:00",
}


def read(p):
    return Path(p).read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


def score(task, pair):
    group, q, gold, a, d, t = task
    assert len(pair) == 2
    hit = all(x["hit"] for x in pair)
    exact = all(x["exact"] for x in pair)
    normal = hit and (
        not gold
        or all(
            x["args"] in [dict(action=a, day=d, time=k) for k in {t, times.get(t, t)}]
            for x in pair
        )
    )
    for x in pair:
        assert not x["hit"] or (x["name"] == gold and x["finish"] != "length")
        assert x["exact"] == (
            x["hit"] and (not gold or x["args"] == dict(action=a, day=d, time=t))
        )
    assert not exact or normal
    return [hit, exact, normal]


def check(nine, decision=False):
    path = Path("nine" if nine else ".")
    meta = load(path / "fit.json")
    raw = load("decision.json" if decision else path / "holdout.json")
    adapter = (path / "paired.gguf").read_bytes()
    assert meta["sha256"] == raw["sha256"] == hashlib.sha256(adapter).hexdigest()
    assert meta["base_sha"] == (
        "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"
        if nine
        else "81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490"
    )
    assert meta["train"] == len(train_cases()) and meta["dev"] == len(train_cases(True))
    assert meta["selected"] == max(meta["trials"], key=lambda t: (t[4], -t[5]))
    tasks = raw["tasks"]
    assert tasks == [
        list(t) for t in (new_cases() if decision else cases() if nine else holdout())
    ]
    groups = [t[0] for t in tasks]
    assert set(raw["results"]) == (
        {"base", "decision", "rule"}
        if decision
        else {"base", "scoped", "rule"}
        if nine
        else {"base", "paired", "rule", "paired_rule"}
    )
    out = dict(
        train=meta["train"],
        dev=meta["dev"],
        selected=meta["selected"],
        size=len(adapter),
        peak_rss=meta["peak_rss"],
        seconds=meta["seconds"],
        service_peak_mib=raw.get("peak_mib", raw.get("runtime", {}).get("peak")),
        groups={g: groups.count(g) for g in sorted(set(groups))},
        scores={},
        math={},
    )
    for name, rows in raw["results"].items():
        assert len(rows) == len(tasks)
        if decision:
            for task, pair in zip(tasks, rows):
                for pred in pair:
                    if name == "rule" or not eligible(task[1]):
                        assert pred["selected"] is None
                    elif pred["hit"]:
                        assert pred["selected"] == pred["name"] == task[2]
                    assert not pred["hit"] or pred["finish"] == "stop"
        scores = [score(t, p) for t, p in zip(tasks, rows)]
        overall = [
            sum(s[i] for g, s in zip(groups, scores) if g != "none") for i in range(3)
        ]
        by_group = {
            g: sum(s[0] for k, s in zip(groups, scores) if k == g)
            for g in out["groups"]
        }
        changes = [
            sum(
                t[2] != "" and all(k["hit"] for k in pair) == before and s[0] != before
                for t, pair, s in zip(tasks, raw["results"]["base"], scores)
            )
            for before in (False, True)
        ]
        out["scores"][name] = dict(
            tool=overall[0],
            names_only=sum(
                bool(t[2]) and all(v["name"] == t[2] for v in pair)
                for t, pair in zip(tasks, rows)
            ),
            truncated=sum(v["finish"] == "length" for pair in rows for v in pair),
            exact=overall[1],
            normalized=overall[2],
            by_group=by_group,
            fixed=changes[0],
            lost=changes[1],
        )
    for mode, answers in raw.get("math", {}).items():
        assert len(answers) == 100
        out["math"][mode] = dict(
            correct=sum(
                v == str((i // 10 - i % 10) % 10) for i, v in enumerate(answers)
            ),
            changed=sum(v != b for v, b in zip(answers, raw["math"]["base"])),
        )
    if nine:
        assert raw["enabled"] == [eligible(t[1]) for t in tasks]
        out["enabled"] = sum(raw["enabled"])
    else:
        for name, ref in [("rollback", "base"), ("restart", "paired")]:
            assert len(raw[name]) == 10
            out[name] = dict(
                identical=sum(a == b for a, b in zip(raw[name], raw["results"][ref])),
                same_tool=sum(
                    [x["name"] for x in a] == [x["name"] for x in b]
                    for a, b in zip(raw[name], raw["results"][ref])
                ),
            )
    return out, raw


def runtime():
    l = load("live.json")
    r = l["runtime"]
    assert len(l["jobs"]) == 5 and all(
        len(j["stages"]) == 3 and j["status"] == "完成" for j in l["jobs"]
    )
    interrupts = sum(j["interrupts"] for j in l["jobs"])
    assert interrupts >= 3 and r["starts"] == 1 and r["peak"] < r["budget"]
    assert "C90" in l["checks"][2]["answer"] and l["checks"][2]["meta"]["memories"]
    for i, t in [(1, "calculate"), (3, "clock")]:
        assert any(x["name"] == t and x["ok"] for x in l["checks"][i]["meta"]["tools"])
    a = load("release.json")
    assert (
        a["before"]["starts"] == 1
        and not a["released"]["current"]
        and a["after"]["starts"] == 2
        and "X31" in a["after"]["answer"]
    )
    p = load("pressure.json")
    for k, v in [("6250", "无缓存"), ("5000", "内存不足")]:
        assert p[k][-1]["mode"] == v and p[k][-1]["starts"] == 2
    assert all(str(130 + i) in row["output"] for i, row in enumerate(p["6250"]))
    rows = load("long.json")
    sizes = [v["prompt_tokens"] for v in rows if v["kind"] == "long"]
    assert (
        len(sizes) == 5 and len(rows) == 10 and min(sizes) > 7400 and max(sizes) < 8000
    )
    assert rows[-1]["peak"] < 8192 and rows[-1]["starts"] == 1
    return dict(
        peak=r["peak"],
        interrupts=interrupts,
        stages=15,
        release=a["released"]["current"],
        pressures={k: v[-1]["peak"] for k, v in p.items()},
        tokens=[min(sizes), max(sizes)],
        long_peak=rows[-1]["peak"],
        long_correct=sum(
            v["answer"] == v["expected"] for v in rows if v["kind"] == "long"
        ),
        short_correct=sum(
            v["answer"] == v["expected"] for v in rows if v["kind"] == "short"
        ),
    )


def main():
    summary = {"runtime": runtime()}
    raw = {}
    for key in ["4B", "9B"]:
        summary[key], raw[key] = check(key == "9B")
    summary["decision"], raw["decision"] = check(True, True)
    cycle = load("cycle.json")
    assert set(cycle["peaks"]) >= {"before", "fit", "tokenize", "adapt", "rollback"}
    assert cycle["runtime"]["starts"] == 2 and not cycle["runtime"]["overruns"]
    assert cycle["peak"] == max(v["combined"] for v in cycle["peaks"].values())
    for stage in ["before", "adapt", "rollback"]:
        assert len(cycle[stage]) == 4
        for v in cycle[stage]:
            assert v["correct"] == (v["names"] == [v["expected"]] * 2)
            assert v["enabled"] == (stage == "adapt" and eligible(v["text"]))
    summary["cycle"] = dict(
        peak=cycle["peak"],
        phases={k: v["combined"] for k, v in cycle["peaks"].items()},
        same_sha=cycle["sha256"] == raw["9B"]["sha256"],
        correct={
            k: sum(r["correct"] for r in cycle[k])
            for k in ["before", "adapt", "rollback"]
        },
        same_outputs=cycle["before"] == cycle["rollback"],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    Path("summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    html = read(Path(__file__).with_name("viewer.template.html"))
    payload = json.dumps(
        dict(summary=summary, raw=raw), ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    Path("实验对照.html").write_text(html.replace("__DATA__", payload))


if __name__ == "__main__":
    main()
