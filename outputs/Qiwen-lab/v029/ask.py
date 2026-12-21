"""Local demo. Uses only synthetic memories. Context flags simulate trusted sensors."""

import argparse
import contextlib
import io
import fcntl
import json
import tempfile
from pathlib import Path

import numpy as np

from measure import read, sha, worker
from recall import context_gate, decide, similarities
from twins import build


def ask(text, observed, source, root, learned=False):
    from plastic import predict

    from sense import extract

    log = read(root / "train.json")
    assert sha(root / "plastic.npz") == log["network"]
    assert sha(root / "features.npz") == log["features"]
    assert sha("twins.txt") == read(root / "protocol.json")["twins.txt"]
    _, records, _, saved, labels = build()
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x, pool, _, _ = extract([text, "7 加 1 等于几？", "资料分拣。"])
        with np.load(root / "plastic.npz") as w:
            z = predict(dict(w), x[:1])[0, 4:]
        with np.load(root / "features.npz") as t:
            sim = similarities(t["bank"], pool[:1])[-1, 0]
    rank = np.argsort(-z[np.array(labels)[:, 1]], kind="stable")[:3]
    result = {
        "线索": text,
        "联想编号（从1起）": (rank + 1).tolist(),
        "模拟观察": observed,
        "来源": source,
    }
    good = [j for j in rank if context_gate(saved[j], observed, source) == "match"]
    if not good:
        reason = (
            "unverified"
            if source != "local"
            else "missing"
            if None in observed
            else "conflict"
        )
        if source == "local" and max(sim[rank]) < 0.54:
            reason = "unfamiliar"
        return result, reason
    j = int(max(good, key=lambda k: sim[k]))
    result["候选相似度"] = float(sim[j])
    if not learned and float(sim[j]) < 0.54:
        return result, "unfamiliar"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            worker("check", [(records[j], text)], root)
        with np.load(root / "check.npz") as z:
            votes = z["scores"][0].tolist()
    result["两次支持分差"] = votes
    if learned:
        from learn import infer, features

        assert (
            sha("learned/units.json") == read("learned/lock.json")["learned/units.json"]
        )
        score = infer(read("learned/units.json")["joint"], features(sim[j], votes))
        result["学习门分数"] = score
        reason = "confirmed" if score >= 0.5 else "unsupported"
    else:
        reason = decide(True, saved[j], observed, [sum(votes) / 2] * 2, source)
    if reason == "confirmed":
        result["命中的合成经历"] = records[j]
    return result, reason


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text")
    p.add_argument("--companion", choices=list("甲乙丙丁"))
    p.add_argument("--trip", choices=list("一二三"))
    p.add_argument("--source", choices=["local", "cloud", "hearsay"], default="local")
    p.add_argument("--learned", action="store_true", help="使用学习门进行实验")
    a = p.parse_args()
    text = a.text.strip()
    if not text or len(text) > 100 or "<|" in text or "\n" in text:
        p.error("请输入不超过 100 字的单句。")
    result, reason = ask(
        text, (a.companion, a.trip), a.source, Path("extra"), a.learned
    )
    result["实验判断"] = dict(
        unverified="外部提示，只供联想。",
        conflict="联想与观察不一致，暂缓。",
        missing="有点熟悉。是哪次旅程，和谁同行？",
        unfamiliar="没有足够相似的候选。",
        unsupported="有点熟悉，但记录不足以支持这句话。",
        confirmed="模拟记录支持这次经历。",
    )[reason]
    print(json.dumps(result, ensure_ascii=False, indent=2))
