"""Read-only pre-update performance on the same examples under a moving or fixed model."""

from pathlib import Path
from statistics import mean

from common_night import WORK, get, save, sha, stamp


def factory():
    import numpy as np

    ref = get("signals.json")
    assert ref["tag"] == sha("stream.json")
    scores = []
    for j, digest in enumerate(ref["hashes"]):
        file = WORK / f"signal{j:02}.npz"
        assert sha(file) == digest
        with np.load(file) as f:
            scores.extend(f["pair"].tolist())
    assert len(scores) == 2000
    return scores


def outcome(pair, flip=False):
    return [int(b > a) == (y ^ flip) for (a, b), y in zip(pair, (1, 0), strict=True)]


def segment(trace, fixed):
    rows = []
    for step in trace:
        start = 2 * step["id"]
        a = outcome(fixed[start : start + 2])
        b = outcome(step["score"])
        rows.append([sum(a), sum(b), int(all(a)), int(all(b))])
    return [sum(c) for c in zip(*rows, strict=True)]


def summarize():
    fixed = get("lesson_factory.json")
    assert fixed["source"] == sha("signals.json")
    if not Path("drift_ref.json").exists():
        return [], "等待第一轮教学结果。"
    ref = get("drift_ref.json")["results"]
    records = {}
    for seed, k, j in get("drift_plan.json")["schedule"]:
        if k != "same":
            continue
        p = Path(f"drift-{seed}-{k}-{j:02}.json")
        if not p.is_file():
            continue
        item = get(p)
        if j == 1:
            first = item["trace"][0]
            i = 2 * first["id"]
            assert first["score"] == fixed["scores"][i : i + 2]
        scores = segment(item["trace"], fixed["scores"])
        results = item["results"]
        far = [
            100 * (results[key]["hits"] - ref[key]["hits"]) / 32
            for key in ("same", "paraphrase")
        ]
        records.setdefault(j, []).append([*scores, *far])
    rows = []
    for j, samples in sorted(records.items()):
        base, live, pairs, updated, direct, other = [
            mean(c) for c in zip(*samples, strict=True)
        ]
        rows.append(
            [
                j * 100,
                len(samples),
                f"{base / 2:.2f}",
                f"{live / 2:.2f}",
                f"{(live - base) / 2:+.2f}",
                f"{updated - pairs:+.2f}",
                f"{direct:+.2f}",
                f"{other:+.2f}",
            ]
        )
    note = "只看偏好不变路径。每百轮的 200 道教学题，各自先作答再看标签，同题对照出厂模型。整对增量按 100 对里两题均答对的数量差计算。后两列为该段末在 32 条留出事实上的准确率变化。各差值以出厂为基准，准确率差用百分点表示。教学题共享句式，不能据此推断新情境迁移。"
    return rows, note


if __name__ == "__main__":
    path = Path("lesson_factory.json")
    assert not path.exists()
    save(path, {"time": stamp(), "source": sha("signals.json"), "scores": factory()})
