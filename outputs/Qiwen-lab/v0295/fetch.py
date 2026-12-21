"""Retrieve local event receipts. No questions, scored test cases or model calls."""

import sys, asyncio, random, hashlib, json, re, time, statistics
from pathlib import Path
from importlib.metadata import version
from receipts import offline, Scorer, tickets, batches, SQLiteIndex, LancePassage
from io292 import read, write, sha


def facts(obs):
    return tuple(t["people"].index(v) for t in obs["trials"] for v in t["final"])


def corpus():
    rows = read("formal/records.json")
    rng = random.Random(2952)
    docs = []
    tasks = []
    refs = rng.sample(range(100000, 999999), 50)
    for i in range(48):
        ticket = rows[i]["ticket"] if i < 20 else f"TK{395001 + i}"
        batch = f"GY{refs[i]}"
        orig = facts(rows[i % 20]["obs"])
        other = facts(rows[(i + 4) % 20]["obs"])
        changed = i < 20 and i % 4 == 0
        v = 2 if changed else 1
        docs.append(f"本地领用单 {ticket} 关联批次 {batch} 采用版本 V{v} 。")

        def receipt(answer, n, source="本地"):
            return (
                f"{source}回执 {batch} 版本 V{n} 终局 "
                + " ".join(map(str, answer))
                + " 。"
            )

        docs.append(receipt(other, v, "外部"))
        if i not in (20, 21):
            first = receipt(other if changed else orig, 1)
            docs.append(first)
            if changed:
                docs.append(receipt(orig, 2))
            if i in (22, 23):
                docs.append(receipt(other, 1))
            if i % 3 == 0:
                docs.append(first + " 复印件")
        if i < 24:
            tasks.append(
                dict(
                    query=f"领用单 {ticket} 的批次和终局回执",
                    ticket=ticket,
                    original=list(other if changed else orig),
                    expected=list(orig) if i < 20 else None,
                )
            )
    rng.shuffle(docs)
    return docs, tasks


def resolve(q, items):
    headers = {
        (b, n)
        for s in items
        if s.startswith("本地领用单") and tickets(q) & tickets(s)
        for b in batches(s)
        for n in re.findall(r"版本 V(\d+)", s)
    }
    if len(headers) != 1:
        return None
    batch, v = next(iter(headers))
    pattern = rf"^本地回执 {batch} 版本 V{v} 终局 ([0-3] [0-3] [0-3] [0-3]) 。"
    data = {x for s in items for x in re.findall(pattern, s)}
    return [int(x) for x in data.pop().split()] if len(data) == 1 else None


async def test(out):
    docs, tasks = corpus()
    path = out / "episodes.sqlite"
    digest = hashlib.sha256(json.dumps(docs).encode()).hexdigest()
    if not path.exists():
        passages = [
            LancePassage(title="交接凭据", content=s, source_id=str(i))
            for i, s in enumerate(docs)
        ]
        with SQLiteIndex.create(path, passages, corpus_digest=digest) as db:
            assert db.check_integrity()
    times = []
    with SQLiteIndex.open(path, corpus_digest=digest) as db:
        for t in tasks:
            start = time.perf_counter()
            r = await db.search(
                t["query"],
                scorer=Scorer(),
                candidate_k=12,
                seed_k=2,
                max_hops=1,
                expansion_term_limit=12,
            )
            times.append(time.perf_counter() - start)
            t["hits"] = [a["content"] for a in r["candidates"][:8]]
            for k, seq in (
                ("bm25", [a["content"] for a in r["baseline"][:8]]),
                ("sag", t["hits"]),
                ("exact", docs),
            ):
                t[k] = resolve(t["query"], seq)
    stats = {
        k: [
            sum(t[k] == t["expected"] for t in tasks[:20]),
            sum(t[k] is not None for t in tasks[20:]),
        ]
        for k in ("bm25", "sag", "exact")
    }
    print("median ms", round(statistics.median(times) * 1000, 2), len(docs), stats)
    return dict(
        sha=digest, version=version("zleap-sag2"), n=len(docs), stats=stats, rows=tasks
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    write(
        out / "seal.json",
        {
            p: sha(p)
            for p in [
                "fetch.py",
                "ledger.md",
                "formal/records.json",
                "../v0294/receipts.py",
            ]
        },
    )
    write(out / "retrieved.json", asyncio.run(test(out)))
