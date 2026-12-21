"""Seal both collections first, then evaluate them with identical frozen code."""

import json
import subprocess
import sys
from pathlib import Path
from datasets import historical, later, newer, OLD
from experiment import extract_roles, run_all, save
from measure import read, sha, write

SEEDS = {"everyday": 12917, "complex": 12918}
FILES = [
    "run.py",
    "env.sh",
    "design.md",
    "binding.py",
    "datasets.py",
    "experiment.py",
    "encode_rel.py",
    "everyday.txt",
    "complex.txt",
    "../v029/twin_train.py",
    "../v029/sense.py",
    "../v029/worker.py",
    "../v029/learned/units.json",
    "../v029/learn.py",
    "../v028/plastic.py",
    "../phase3/stream_fit.py",
    "../v029/recall.py",
]


def prepare():
    seen = {s for d in historical() for s in d.bank + d.queries}
    seen.update(read("pilot.json"))
    result = {}
    for name, seed in SEEDS.items():
        bank, qs, ctx, labels = newer(name + ".txt", seed)
        assert seen.isdisjoint(bank + qs)
        seen.update(bank + qs)
        result[name] = bank, qs, ctx, labels
    return result


def run(root):
    data = prepare()
    root.mkdir()
    write(root / "seal.json", {f: sha(f) for f in FILES + ["pilot.json"]})
    for name, inputs in data.items():
        out = root / name
        out.mkdir()
        bank, qs, _, labels = inputs
        subprocess.run(
            [sys.executable, str(OLD / "twin_train.py"), str(out)],
            input=json.dumps([bank, labels, qs]),
            text=True,
            check=True,
        )
        extract_roles(out, set(bank + qs))
        rows = run_all([later(name, out, inputs)], out, True, False)
        save(rows, out)
        print(name, "finished", flush=True)
    assert all(sha(k) == v for k, v in read(root / "seal.json").items())
    write(
        root / "manifest.json",
        {str(f.relative_to(root)): sha(f) for f in root.rglob("*") if f.is_file()},
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
