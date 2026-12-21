"""Direct frozen Qwen, independent evidence checks with both answer orders."""

import sys, subprocess, json
from pathlib import Path
import numpy as np
from io292 import read, write, sha
from worlds import TYPES, build, probes, sentence, claim


def locate(bank, q):
    if q["source"] != "local" or None in q["ctx"]:
        return None
    hit = [
        i for i, w in enumerate(bank) if w["ctx"] == q["ctx"] and w["item"] == q["item"]
    ]
    return hit[0] if len(hit) == 1 else None


def jobs():
    pairs = set()
    for g in TYPES:
        b, k = build(g)
        for _, _, q in probes(b, k):
            j = locate(b, q)
            if j is not None:
                pairs.add((sentence(b[j]), claim(q)))
    return sorted(pairs)


def run(path):
    pairs = jobs()
    path.mkdir()
    write(path / "jobs.json", pairs)
    for offset in range(0, len(pairs), 120):
        out = path / (str(offset) + ".npz")
        r = subprocess.run(
            [sys.executable, "../v029/worker.py", "check", str(out)],
            input=json.dumps(pairs[offset : offset + 120]),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        write(out.with_suffix(".json"), dict(**json.loads(r.stdout), sha=sha(out)))
        print(offset, flush=True)


def votes(path):
    data = jobs()
    assert list(map(list, data)) == read(path / "jobs.json")
    values = []
    for i in range(0, len(data), 120):
        f = path / (str(i) + ".npz")
        assert sha(f) == read(f.with_suffix(".json"))["sha"]
        with np.load(f) as z:
            values.extend(z["scores"].tolist())
    return dict(zip(data, values, strict=True))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
