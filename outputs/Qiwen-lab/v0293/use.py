"""Single-user toy world: one explicitly marked actor per clause, arbitrary actor name."""

import sys, subprocess, tempfile, json
import numpy as np
from pathlib import Path
from network import softmax
from io292 import read, sha
from bundle import transform


def simulate(story, vectors, m):
    names = list(dict.fromkeys(story["start"] + [a for a, _ in story["steps"]]))
    state = np.eye(len(names))[[names.index(p) for p in story["start"]]]
    out = []
    for actor, phrase in story["steps"]:
        text = phrase.replace("{人}", "小林")
        scores = vectors[text] @ m["w"]
        code = int(scores.argmax())
        p = softmax((np.append(m["proto"][code], 0.25) @ m["rule"]).reshape(2, 3))
        state = p @ np.vstack([state, np.eye(len(names))[names.index(actor)]])
        owner, holder = [names[i] for i in state.argmax(axis=1)]
        out.append(
            dict(
                观察=phrase.replace("{人}", actor),
                原型=code + 1,
                物主=owner,
                保管人=holder,
                前两名分差=round(float(np.diff(np.sort(scores)[-2:])[0]), 3),
            )
        )
    return out


def run(stories):
    info = read("semantic.json")
    assert sha("semantic.npz") == info["sha"]
    sentences = set(["一件物品。", "有人路过。"])
    for s in stories:
        if len(s["start"]) != 2 or not s["steps"]:
            raise ValueError("需要提供起始物主、保管人和至少一个步骤")
        for name, p in s["steps"]:
            if not name or p.count("{人}") != 1:
                raise ValueError("每一步只标记一个人")
            sentences.add(p.replace("{人}", "小林"))
    with tempfile.TemporaryDirectory() as d, np.load("semantic.npz") as m:
        folder = Path(d) / "run"
        subprocess.run(
            [sys.executable, "extractor.py", str(folder)],
            input=json.dumps(sorted(sentences)),
            text=True,
            check=True,
            stdout=sys.stderr,
        )
        vectors = {}
        for f in folder.glob("*.npz"):
            assert read(f.with_suffix(".json"))["model"] == info["model"]
            with np.load(f) as z:
                vectors.update(zip(z["texts"], transform(z, m), strict=True))
        return [simulate(s, vectors, m) for s in stories]


if __name__ == "__main__":
    print(json.dumps(run(read(sys.argv[1])), ensure_ascii=False, indent=2))
