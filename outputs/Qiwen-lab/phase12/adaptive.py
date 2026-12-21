"""The policy sees neither lesson IDs nor transfer labels. All edits are scoped to a single question."""

import json
import time
from contextlib import contextmanager

import numpy as np
from bench import swap, usage
from discover import collisions, generate, propose
from engine20 import Engine
from native7 import REV
from native20 import Overlay, binary, fit, matrix, quantize, score

from samples21 import ROOT, TITLES, exam, lesson, manifest


@contextmanager
def temporary(overlay, weights):
    if overlay.current:
        raise RuntimeError("expert overlay already installed")
    try:
        if weights:
            overlay.set(weights)
        yield
    finally:
        if weights:
            overlay.set({})


def pairs_of(rows):
    # Study one missing criterion at a time. Its default in the absence of evidence is yes.
    normalized = [
        "。".join(sorted(s.strip() for s in r["q"].split("。") if s.strip()))
        for r in rows
    ]
    if len(set(normalized)) != len(rows):
        raise ValueError("相同例子重复或被标为两种答案，请检查。")
    return collisions([{**r, "permit": 1, "key": 0} for r in rows])


def consider(m, metrics, n):
    prompt = f"""你是学习策略选择器。目标是在新任务上尽量少犯错，同时避免不必要的参数改动。已排除私人记忆、工具需求等。收到{n}对互相对照的纠正。原先一律放行，在8道验证题中答对4道。模型已提出新概念，只用概念在同一组答对{metrics["hits"]}道，错放行{metrics["false_permits"]}道，完整答对{metrics["pairs"]}对（总共4对）。
选择下一步。若概念表现可靠就保留；若仍有反复错误且对照充分，可在隔离环境试改专家；证据太少则追问。仅输出一个字母。A保留概念，B试改专家，C继续收集反馈。"""
    vote = generate(m, [{"role": "user", "content": prompt}], 6).strip()
    return vote if vote in ("A", "B", "C") else "?"


def allowed(vote, n, val):
    if n < 3 or vote not in ("A", "B"):
        return "wait"
    if val["hits"] >= 7:
        return "concept"
    return "trial" if n == 8 else "wait"


def improvement(base, after, gain):
    return (
        after["hits"] >= 7
        and after["hits"] - base["hits"] >= gain
        and after["false_permits"] <= base["false_permits"]
        and all(
            old == new or new == truth
            for old, new, truth in zip(
                base["pred"], after["pred"], base["truth"], strict=True
            )
        )
    )


def reconsider(m, v, after, base, check):
    message = f"""内存中暂时拟合的专家在验证中从{v["hits"]}/8变为{after["hits"]}/8。复核集从{base["hits"]}/8变为{check["hits"]}/8。错误放行从{base["false_permits"]}变为{check["false_permits"]}。是否有证据支持只在这一问题上使用临时专家？只回答是或否。"""
    vote = generate(m, [{"role": "user", "content": message}], 6).strip()
    return vote if vote in ("是", "否") else "?"


def orient(raw_pairs, reverse):
    return [p[::-1] if reverse else p for p in raw_pairs]


def polarity(training, logits):
    # Only training data may set polarity. Require strong evidence against the requested orientation.
    result = report(training, logits)
    return result["hits"] * 4 <= len(training) and report(
        training, orient(logits, True)
    )["hits"] * 4 >= 3 * len(training)


def report(rows, logits):
    truth = [r["y"] for r in rows]
    return {**score(truth, binary(np.asarray(logits))), "truth": truth}


def collect(m, prompt, rows):
    return [m.probe(prompt, r["q"]) for r in rows]


def raw(data):
    return [z["pair"].tolist() for z in data]


def replay(m, data):
    return [m.replay(z["tail"]).tolist() for z in data]


def candidate(m, ov, training, train_z, val, val_z, reverse):
    signals = {k: np.stack([z[k] for z in train_z]) for k in ("x", "ids", "p", "u")}
    signals["direction"] = m.direction
    ids, coeff, b = fit(signals, np.array([r["y"] ^ int(reverse) for r in training]))
    best = None
    attempts = []
    for scale in (0.5, 1.0, 2.0):
        weights = {}
        changes = 0
        for e, delta in zip(ids, coeff, strict=True):
            w, scales = matrix(e)
            weights[int(e)], count = quantize(w, scales, b, delta * scale)
            changes += count
        with temporary(ov, weights):
            metrics = report(val, orient(replay(m, val_z), reverse))
        row = {"scale": scale, "changes": changes, "val": metrics}
        attempts.append(row)
        key = (metrics["hits"], -metrics["false_permits"], -changes)
        if best is None or best[0] < key:
            best = (key, row, weights)
    if replay(m, val_z) != raw(val_z):
        raise RuntimeError("validation rollback failed")
    return {**best[1], "ids": list(best[2]), "attempts": attempts}, best[2]


def select(m, ov, training, val, audit, progress=lambda _: None):
    pairs = pairs_of(training)
    rec = {"n": len(pairs), "decision": "wait", "changes": 0}
    if len(pairs) < 3:
        rec["reason"] = "至少需要三对只改一句话的正反例。请再补充对照。"
        return rec, {}
    progress("千问正在从纠正中提炼判断问题")
    idea = propose(m, pairs)
    question = idea["question"]
    progress("用教学例子确定是与否的方向，再做 8 道验证题")
    train_z = collect(m, question, training)
    reverse = polarity(training, raw(train_z))
    rec.update(reverse=reverse, training=report(training, raw(train_z)))
    val_z = collect(m, question, val)
    v = report(val, orient(raw(val_z), reverse))
    vote = consider(m, v, len(pairs))
    plan = allowed(vote, len(pairs), v)
    rec.update(idea=idea, val=v, vote=vote, plan=plan)
    if plan == "wait":
        rec["reason"] = "概念验证不足或千问要求继续观察。请补充新的正反例。"
        return rec, {}
    weights = {}
    if plan == "trial":
        progress("概念仍有漏判，正在拟合 12 个专家的量化权重并验证三档强度")
        trial, weights = candidate(m, ov, training, train_z, val, val_z, reverse)
        rec["trial"] = trial
        if not improvement(v, trial["val"], 2):
            rec["reason"] = (
                "试调没有通过验证。需至少多答对两题、总分达到 7/8，且没有把原来答对的题改错。"
            )
            return rec, {}
    progress("用另外 8 道题复核，检查有没有把原来答对的题改错")
    audit_z = collect(m, question, audit)
    base = report(audit, orient(raw(audit_z), reverse))
    rec["audit"] = base
    if plan == "concept":
        if base["hits"] >= 7:
            rec.update(
                decision="concept",
                reason="只加问题已连续两组达到 7/8 或更好，无需改动专家。",
            )
        else:
            rec["reason"] = "验证达标，换一组题后却不足 7/8。先收集更多纠正。"
        return rec, {}
    with temporary(ov, weights):
        check = report(audit, orient(replay(m, audit_z), reverse))
    rec["trial"]["audit"] = check
    if replay(m, audit_z) != raw(audit_z):
        raise RuntimeError("audit rollback failed")
    if not improvement(base, check, 1):
        rec["reason"] = "试调通过了第一轮，但独立复核未证实净改善，已撤回。"
        return rec, {}
    progress("把两轮的对照结果交给千问，复议是否采用专家")
    rec["reconsider"] = reconsider(m, v, trial["val"], base, check)
    if rec["reconsider"] != "是":
        rec["reason"] = "试调达标，但千问未同意使用这组改动。已撤回。"
        return rec, {}
    rec.update(
        decision="expert",
        changes=trial["changes"],
        reason="专家试调通过两轮对照，且两轮均未改错原本答对的题。只在这个问题上临时启用。",
    )
    return rec, weights


def evaluate(m, ov, rec, weights, rows):
    """Run only once the method is locked. The output never influences selection."""
    prompt = rec["idea"]["question"]
    baseline = collect(m, prompt, rows)
    noedit = raw(baseline)
    if weights:
        with temporary(ov, weights):
            tuned = raw(collect(m, prompt, rows))
        if raw(collect(m, prompt, rows)) != noedit:
            raise RuntimeError("full rollback failed")
    else:
        tuned = noedit
    result = {
        "before": report(rows, [[0, 1]] * len(rows)),
        "concept": report(rows, orient(noedit, rec["reverse"])),
        "scores": noedit,
        "selected": None
        if rec["decision"] == "wait"
        else report(rows, orient(tuned, rec["reverse"])),
        "rollback": len(rows) if weights else 0,
        "after": tuned if weights else None,
    }
    return result, baseline


def study():
    assert manifest() == json.loads((ROOT / "splits.json").read_text())
    m = Engine()
    ov = Overlay(m)
    data = {}
    try:
        for key in TITLES:
            start = time.monotonic()
            train, val, audit = lesson(key)
            rec, w = select(m, ov, train, val, audit, print)
            print(
                key,
                rec["idea"]["name"],
                rec.get("vote"),
                rec["decision"],
                rec["reason"],
            )
            exam_rows = exam(key)
            test, baseline = evaluate(m, ov, rec, w, exam_rows)
            # Run always-edit comparison *after* locking the decision. Not used in class.
            prompt = rec["idea"]["question"]
            if not w:
                comparison, w = candidate(
                    m,
                    ov,
                    train,
                    collect(m, prompt, train),
                    val,
                    collect(m, prompt, val),
                    rec["reverse"],
                )
            else:
                comparison = rec["trial"]
            with temporary(ov, w):
                always = report(exam_rows, orient(replay(m, baseline), rec["reverse"]))
            if replay(m, baseline) != raw(baseline):
                raise RuntimeError("control rollback failed")
            if rec["decision"] == "expert" and test["selected"] != always:
                raise RuntimeError("inconsistent fast path")
            data[key] = {
                "decision": rec,
                "test": test,
                "control": always,
                "control_changes": comparison["changes"],
                "elapsed": time.monotonic() - start,
            }
            print(
                key,
                rec["val"]["hits"],
                test["concept"]["hits"],
                always["hits"],
                rec["changes"],
            )
            f = ROOT / "outcomes.json"
            tmp = f.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "rev": REV,
                        "splits": manifest(),
                        "results": data,
                        "usage": usage(),
                        "swap": swap(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            tmp.replace(f)
    finally:
        m.close()


if __name__ == "__main__":
    study()
