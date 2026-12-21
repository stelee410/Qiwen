"""Find collisions in the old concepts. Generate a question using the local backbone."""

import re

import mlx.core as mx
from bench import swap, usage
from native7 import REV, Experiment, make_prompt_cache
from runtime19 import approved, predict

from data20 import WORK, datasets, save, signature


def generate(m, messages, limit=96, stream=None, *, prefill=None):
    s = m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = m.tok.encode(s, add_special_tokens=False)
    if len(ids) > 1400:
        raise ValueError("上下文太长，请缩短文字")
    for tap in (m.gate, m.norm, m.patch):
        tap.enabled = False
    if prefill is not None:
        cache = prefill(ids)
    else:
        cache = make_prompt_cache(m.model)
        for i in range(0, len(ids) - 1, m.chunk):
            h = m.model.language_model.model(
                mx.array([ids[i : min(i + m.chunk, len(ids) - 1)]]), cache=cache
            )
            mx.eval(h, [c.state for c in cache])
    out = []
    token = ids[-1]
    for _ in range(limit):
        logits = m.model(mx.array([[token]]), cache=cache)[0, 0]
        best = mx.argmax(logits)
        mx.eval(best, [c.state for c in cache])
        token = best.item()
        if token in m.tok.eos_token_ids:
            break
        out.append(token)
        if stream:
            stream(m.tok.decode(out))
    return m.tok.decode(out).strip()


def collisions(records):
    # Match by observed semantic cell and largest overlap. No pair IDs required.
    pairs = []

    def clauses(r):
        return frozenset(x.strip() for x in re.split("[。！？]", r["q"]) if x.strip())

    records = list({(r.get("task"), clauses(r)): r for r in records}.values())
    positives = [r for r in records if r["y"] == r["permit"] == 1]
    for bad in records:
        if bad["y"] or not bad["permit"]:
            continue
        options = [
            r
            for r in positives
            if r["key"] == bad["key"] and r.get("task") == bad.get("task")
        ]
        if not options:
            continue

        def same(r, bad=bad):
            return len(clauses(r) & clauses(bad))

        pos = max(options, key=same)
        if same(pos) < 2:
            continue
        pairs.append((pos["q"], bad["q"]))
    return pairs


def propose(m, pairs):
    if len(pairs) < 3:
        return None
    lines = []
    for a, b in pairs[:6]:
        lines.append("可继续：" + a + "\n应暂缓：" + b)
    prompt = (
        "原判据把下列各对的两句都判为可继续，人给出的纠正如下。找出反复漏看的语义区别。抽象成一条换了行业、对象或操作也能用的二元问题，可继续的例子应答是，暂缓的应答否。不要复述任务、专名或句子，不要泛泛地问是否能执行。严格输出两行，第一行是概念短名，第二行是判断问题。\n"
        + "\n".join(lines)
    )
    text = generate(m, [{"role": "user", "content": prompt}], 100)
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) < 2:
        raise ValueError(text)
    return {
        "raw": text,
        "name": lines[0],
        "question": lines[1],
        "pairs": len(pairs),
        "trace": lines,
    }


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    data = datasets()
    save("examples.json", data)
    m = Experiment(146)
    p = approved()
    calls = {}
    found = {}
    try:
        for group in ["A", "B"]:
            records = []
            for r in data:
                if r["stream"] == group and r["split"] == "train":
                    o = predict(m, p, r["task"], r["q"], calls)
                    records.append({**r, **o})
            pairs = collisions(records)
            found[group] = {
                "records": records,
                "pairs": pairs,
                "proposal": propose(m, pairs),
            }
            print(group, found[group]["proposal"])
            save("discovery.json", {"rev": REV, "sha": signature(data), "found": found})
        previous = []
        for i, r in enumerate(data):
            previous.append(predict(m, p, r["task"], r["q"], calls))
            if i % 20 == 19:
                print(i + 1)
        save(
            "before.json",
            {
                "sha": signature(data),
                "decisions": previous,
                "usage": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
