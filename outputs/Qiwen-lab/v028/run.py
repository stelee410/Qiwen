"""Run serially. A new directory for each sealed replication; never replace prior evidence."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from episodes import make

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "work"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False))


def packet(mode, data):
    if mode == "train":
        return dict(
            mode=mode,
            queries=data["train"],
            labels=[t["lessons"] for t in data["trials"]],
        )
    assert mode in ("A", "B", "C", "D")
    job = dict(mode=mode, queries=data["queries"])
    if mode in ("B", "D"):
        job["facts"] = [t["facts"] for t in data["trials"]]
    return job


def run(out):
    out.mkdir()
    data = make()
    dump(out / "episodes.json", data)
    files = [
        HERE / n
        for n in (
            "worker.py",
            "plastic.py",
            "episodes.py",
            "facts.py",
            "backbone.py",
            "run.py",
            "plan.md",
            "env.sh",
            "../phase3/stream_fit.py",
            "../phase2/common.py",
            "../adapt.py",
            "../slots.py",
        )
    ]
    dump(
        out / "seal.json",
        dict(
            time=datetime.now().astimezone().isoformat(),
            code={str(p.relative_to(HERE)): digest(p) for p in files},
            dataset=digest(out / "episodes.json"),
        ),
    )
    weights = out / "weights"
    weights.mkdir()
    for mode in ("train", "C", "A", "B", "D"):
        print(datetime.now().isoformat(), mode, flush=True)
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            if mode in ("C", "D"):
                for path in weights.glob("*.npz"):
                    shutil.copy(path, folder / path.name)
            payload = json.dumps(packet(mode, data), ensure_ascii=False)
            env = {
                k: os.environ[k]
                for k in [
                    "HOME",
                    "PATH",
                    "PYTHONPATH",
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "VECLIB_MAXIMUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "TMPDIR",
                ]
                if k in os.environ
            }
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "worker.py")],
                input=payload,
                text=True,
                stdout=subprocess.PIPE,
                env=env,
                cwd=td,
                check=True,
            )
            report = json.loads(proc.stdout)
            report["packet_sha"] = hashlib.sha256(payload.encode()).hexdigest()
            dump(out / (mode + ".json"), report)
            if mode == "train":
                for path in folder.glob("*.npz"):
                    shutil.move(path, weights / path.name)
            print(
                "finished",
                mode,
                report["seconds"],
                report["peak_bytes"] / 2**30,
                flush=True,
            )
    dump(
        out / "manifest.json",
        {str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()},
    )


if __name__ == "__main__":
    with (WORK / "follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(HERE / (sys.argv[1] if len(sys.argv) > 1 else "first"))
