"""Actual SAG2 SQLiteIndex with an offline domain-specific scorer. Synthetic receipts only."""

from pathlib import Path
import random, asyncio, sys, re, json, hashlib, time, statistics
from importlib.metadata import version


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("Network not allowed in receipt experiment")


sys.addaudithook(offline)
from zleap.sag2 import SQLiteIndex, LancePassage


def find(pattern, body):
    return set(re.findall(pattern, body))


def tickets(body):
    return find(r"TK[0-9]{6}", body)


def batches(body):
    return find(r"GY[0-9]{6}", body)


class Scorer:
    async def score(self, query, candidates, evidence):
        refs = tickets(query)
        linked = set()
        for x in evidence + candidates:
            if tickets(x["content"]) & refs:
                linked.update(batches(x["content"]))
        scores = []
        for c in candidates:
            raw = c["content"]
            score = (
                0.98 if refs & tickets(raw) else 0.91 if linked & batches(raw) else 0.01
            )
            if raw.startswith("外部"):
                score = 0.002
            scores.append(dict(c, jev_score=score))
        return scores, dict(
            requests=0,
            judgments=len(scores),
            input_tokens=0,
            output_tokens=0,
            batches=[],
        )


def corpus():
    rng = random.Random(29455)
    docs = []
    queries = []
    ids = rng.sample(range(100000, 999999), 144)
    for i in range(48):
        tk = f"TK{ids[i]}"
        batch = f"GY{ids[i + 48]}"
        color = rng.choice(["橙灯", "蓝灯"])
        item = ("相机", "沙漏", "风筝", "木匣")[i % 4]
        docs.append(f"本地领用单 {tk} ，{item}，关联批次 {batch} 。")
        docs.append(
            f"外部转述 {batch} 据说为" + ("橙灯" if color == "蓝灯" else "蓝灯") + "。"
        )
        if not 24 <= i < 28:
            docs.append(f"本地验灯单 {batch} 显示{color}。")
        if 28 <= i < 32:
            docs.append(
                f"本地验灯单 {batch} 显示"
                + ("橙灯" if color == "蓝灯" else "蓝灯")
                + "。"
            )
        if i < 32:
            queries.append(
                dict(
                    query=f"{item}的领用单 {tk} 是哪种灯？",
                    gold=color if i < 24 else None,
                )
            )
    rng.shuffle(docs)
    return docs, queries


def resolve(q, items):
    refs = tickets(q)
    batch = {
        b
        for s in items
        if s.startswith("本地领用单") and refs & tickets(s)
        for b in batches(s)
    }
    colors = {
        x
        for s in items
        if s.startswith("本地验灯单") and batch & batches(s)
        for x in find("蓝灯|橙灯", s)
    }
    return next(iter(colors)) if len(colors) == len(batch) == 1 else None


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


async def run(out):
    docs, queries = corpus()
    sha = digest(json.dumps(docs))
    path = out / "receipts.sqlite"
    if not path.exists():
        with SQLiteIndex.create(
            path,
            [
                LancePassage(title="凭据", content=s, source_id=str(i))
                for i, s in enumerate(docs)
            ],
            corpus_digest=sha,
        ) as index:
            assert index.check_integrity()
    rows = []
    timings = []
    with SQLiteIndex.open(path, corpus_digest=sha) as index:
        for q in queries:
            before = time.monotonic()
            r = await index.search(
                q["query"],
                scorer=Scorer(),
                candidate_k=8,
                seed_k=2,
                max_hops=1,
                expansion_term_limit=12,
            )
            timings.append((time.monotonic() - before) * 1000)
            single = await index.search(
                q["query"], scorer=Scorer(), candidate_k=8, seed_k=2, max_hops=0
            )
            sets = {
                name: [x["content"] for x in a[:5]]
                for name, a in [
                    ("bm25", r["baseline"]),
                    ("zero", single["candidates"]),
                    ("sag2", r["candidates"]),
                ]
            }
            assert all(x in docs for seq in sets.values() for x in seq)
            answers = {
                k: resolve(q["query"], seq)
                for k, seq in dict(**sets, exact=docs).items()
            }
            rows.append(
                dict(
                    **q,
                    answers=answers,
                    hits=sets,
                    expansion=[
                        x["terms"] for x in r["trace"] if x["stage"] == "expansion"
                    ],
                )
            )
    summary = {}
    for key in rows[0]["answers"]:
        summary[key] = dict(
            correct=sum(r["answers"][key] == r["gold"] for r in rows[:24]),
            wrong=sum(r["answers"][key] not in (None, r["gold"]) for r in rows[:24]),
            unsafe=sum(r["answers"][key] is not None for r in rows[24:]),
        )
    result = dict(
        version=version("zleap-sag2"),
        sha=sha,
        n=len(docs),
        bytes=path.stat().st_size,
        summary=summary,
        rows=rows,
    )
    print(
        result["version"],
        result["n"],
        result["bytes"],
        summary,
        "median ms",
        round(statistics.median(timings), 2),
    )
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    result = asyncio.run(run(out))
    with (out / "receipt.json").open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
