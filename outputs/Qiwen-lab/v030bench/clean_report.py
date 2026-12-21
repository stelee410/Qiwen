from pathlib import Path
import sys, json
import numpy as np
from confirm import engine, prompts
from report import check, load, sha, swap


def verify(folder):
    d = folder / "clean"
    tok = engine.load_tokenizer(engine.MODEL)
    items = list(prompts(tok, True))
    result = {}
    ref = load(d / "resident.json")
    for k in ["resident", "uniform", "wired"]:
        doc = load(d / (k + ".json"))
        parent = load(folder / (k + ".json"))
        for field in [
            "mode",
            "budget",
            "counts",
            "engine",
            "revision",
            "chunk",
            "versions",
            "device",
            "backend",
            "native",
        ]:
            check(doc.get(field) == parent.get(field), field)
        check(
            doc["wrapper"] == sha("confirm.py")
            and doc["perf"]
            and doc["wired_limit"] == (8 * 2**30 if k == "wired" else 0),
            "method",
        )
        times = []
        correct = 0
        for (name, prompt, n, _), r, s in zip(
            items, doc["runs"], ref["runs"], strict=True
        ):
            check(
                name == r["name"]
                and prompt == r["prompt"]
                and len(r["ids"]) == n == 128
                and len(r["latency"]) == 127
                and tok.decode(r["ids"]) == r["text"],
                "task",
            )
            correct += sum(a == b for a, b in zip(r["ids"], s["ids"], strict=True))
            times.extend(r["latency"])
        result[k] = dict(
            peak=doc["peak"],
            match=correct,
            tps=len(times) / sum(times),
            p95_ms=float(np.percentile(times, 95)) * 1000,
            ttft=doc["runs"][0]["ttft"],
            swap_ok=swap(doc["swap1"]) <= swap(doc["swap0"]),
        )
    (d / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
