"""Generate local inputs. Never send trial keys or labels to an MLX worker."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from stimuli import cases


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(p, obj):
    Path(p).write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )


def read(p):
    return json.loads(Path(p).read_text())


def worker(mode, items, folder):
    path = folder / (mode + ".npz")
    if path.exists():
        raise FileExistsError(path)
    cp = subprocess.run(
        [sys.executable, "worker.py", mode, str(path)],
        input=json.dumps(items, ensure_ascii=False),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    print(cp.stdout, flush=True)
    write(folder / (mode + ".json"), dict(**json.loads(cp.stdout), sha=sha(path)))


def main(folder):
    old = Path("../v028/first")
    for name, digest in read(old / "manifest.json").items():
        assert sha(old / name) == digest, name
    scenes = list(cases())
    queries = [q for _, _, qs in scenes for q in qs.values()]
    assert len(queries) == len(set(queries)) == 120
    folder.mkdir()
    paths = [
        "plan.md",
        "stimuli.py",
        "worker.py",
        "sense.py",
        "measure.py",
        "env.sh",
        "../v028/plastic.py",
        "../v028/episodes.py",
        "../v028/fresh.py",
        "../v028/first/manifest.json",
        "../phase3/stream_fit.py",
        "../phase2/common.py",
    ]
    write(folder / "inputs.json", {p: sha(p) for p in paths})
    worker("teach", [s for _, s, _ in scenes], folder)
    worker("query", queries, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
