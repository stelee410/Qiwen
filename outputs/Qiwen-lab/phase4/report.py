"""Recalculate all paired decision scores from saved output tokens, no model required."""

import hashlib, json, statistics
from pathlib import Path
from samples import training, unseen, plans
from itertools import chain


def load(path):
    return json.loads(Path(path).read_text())


def summarize(four):
    folder = Path("four" if four else "weights")
    metadata = load(folder / "versions.json")
    records = metadata["records"]
    assert set(records) == set(plans())
    for k, v in records.items():
        b = (folder / (k + ".gguf")).read_bytes()
        assert (
            plans()[k] == v["ids"]
            and len(b) == v["size"]
            and hashlib.sha256(b).hexdigest() == v["sha"]
        )
    src = load("curve4.json" if four else "curve9.json")
    assert src["tasks"] == unseen()
    runs = src["runs"]
    assert set(runs) == set(
        ["base", "rule", "memory", "restored", "off"] + list(plans())
    )
    metrics = {}
    for k, row in runs.items():
        pairs = row["pairs"]
        assert (
            len(pairs) == 40
            and all(len(x) == 2 for x in pairs)
            and len(row["latency_ms"]) == 80
        )
        expected = [
            "_task" if t["want"] == "add_task" else "_event" for t in src["tasks"]
        ]
        if k == "reverse":
            expected = ["_event" if n == "_task" else "_task" for n in expected]
        hits = [p == [name, name] for name, p in zip(expected, pairs)]
        count = sum(hits)
        assert (
            count == row["correct"]
            and sum(hits[::2]) == row["dated"]
            and sum(hits[1::2]) == row["timed"]
        )
        assert row["order_changes"] == sum(a != b for a, b in pairs)
        metrics[k] = dict(
            total=count,
            paired=sum(a and b for a, b in zip(hits[::2], hits[1::2])),
            reordered=row["order_changes"],
            median_ms=round(statistics.median(row["latency_ms"]), 2),
        )
    groups = {}
    for key in (
        "base",
        "memory",
        "rule",
        "n1",
        "n4",
        "n16",
        "n64",
        "reverse",
        "restored",
        "off",
    ):
        ids = [key] if key in runs else [key + "s" + str(i) for i in range(4)]
        groups[key] = {
            m: statistics.mean(metrics[k][m] for k in ids)
            for m in ("total", "paired", "reordered")
        }
        groups[key].update(
            min=min(metrics[k]["total"] for k in ids),
            max=max(metrics[k]["total"] for k in ids),
            median_ms=round(
                statistics.median(
                    chain.from_iterable(runs[k]["latency_ms"] for k in ids)
                ),
                2,
            ),
        )
    summary = dict(
        groups=groups,
        rows=metrics,
        peak_mib=max(max(v["memory"]) for v in runs.values()),
        rss_mib=metadata["rss"],
        seconds=metadata["seconds"],
        size=records["n64"]["size"],
        restored=runs["restored"]["pairs"] == runs["n64"]["pairs"],
        off=runs["base"]["pairs"] == runs["off"]["pairs"],
        retrieved=sum(map(bool, src["hints"])),
    )
    return summary, {k: v["pairs"] for k, v in runs.items()}


def main():
    stats = {}
    raw = {}
    for m in ("4B", "9B"):
        stats[m], raw[m] = summarize(m == "4B")
    stats["pipeline"] = load("audit.json")
    pipeline = load("pipeline.json")
    for k, n in [("replay", 40), ("extra", 20)]:
        assert len(pipeline[k]["results"]) == n
        assert sum(pipeline[k]["summary"].values()) == n
        assert all(
            stats["pipeline"][k][key] == v for key, v in pipeline[k]["summary"].items()
        )
    guard = load("guard.json")
    assert len(guard) == 40 and all(
        t["expected"] == (t["result"] == "preview") for t in guard
    )
    study = load("preempt4.json")
    assert study["resume"] in range(1, 32)
    assert study["same_digest"] and study["same_outputs"]
    stats["pause"] = {
        k: study[k]
        for k in (
            "yield_seconds",
            "preview_seconds",
            "resume",
            "peak",
            "same_digest",
            "same_outputs",
        )
    }
    live = load("live4.json")
    assert len(live["jobs"]) == 5 and all(
        j["status"] == "完成" and len(j["stages"]) == 3 for j in live["jobs"]
    )
    stats["live"] = dict(
        peak=live["runtime"]["peak"],
        interrupts=sum(j["interrupts"] for j in live["jobs"]),
        starts=live["runtime"]["starts"],
        overruns=live["runtime"]["overruns"],
    )
    Path("summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    payload = dict(
        stats=stats,
        raw=raw,
        tasks=unseen(),
        training=training(),
        plans=plans(),
        flow=[r for k in ("replay", "extra") for r in pipeline[k]["results"]],
    )
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    Path("小模型学习曲线.html").write_text(
        Path(__file__).with_name("dashboard.html").read_text().replace("__DATA__", text)
    )
    for k in stats["4B"]["groups"]:
        print(k, *[stats[m]["groups"][k] for m in ["4B", "9B"]])
    print(stats["pause"], stats["live"])


if __name__ == "__main__":
    main()
