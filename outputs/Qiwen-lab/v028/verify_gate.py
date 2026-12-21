import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from fresh import negatives, probes
from run import HERE, WORK, digest, dump


def main():
    data = json.loads((HERE / "first/episodes.json").read_text())
    dr = HERE / "followup"
    dr.mkdir()
    seen = data["trials"][0]
    tag = [int(y[1] < 0) for y in seen["lessons"]]
    seq = probes() + [
        (r["kind"], q, i)
        for i, (q, r) in enumerate(zip(data["queries"], seen["gold"], strict=True))
        if r["kind"] in ("clue", "guard", "transfer")
    ]
    assert not set(v[1] for v in seq) & set(data["train"] + negatives())
    dump(dr / "probes.json", seq)
    dump(
        dr / "seal.json",
        {
            n: digest(HERE / n)
            for n in (
                "followup.md",
                "fresh.py",
                "gate.py",
                "verify_gate.py",
                "followup/probes.json",
                "first/manifest.json",
            )
        },
    )
    for mode in ("fit", "probe", "retrieval"):
        job = {"mode": mode, "queries": [x[1] for x in seq]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            if mode == "fit":
                job.update(
                    queries=data["train"] + negatives(),
                    labels=tag + [2] * len(negatives()),
                )
            elif mode == "probe":
                for path in [dr / "gate.npz", *(HERE / "first/weights").glob("*.npz")]:
                    shutil.copy(path, folder / path.name)
            else:
                shutil.copy(dr / "events.npy", folder / "events.npy")
            result = subprocess.check_output(
                [sys.executable, "-B", str(HERE / "gate.py")],
                input=json.dumps(job),
                cwd=tmp,
                text=True,
            )
            print(mode, len(result), flush=True)
            dump(dr / (mode + ".json"), json.loads(result))
            if mode == "fit":
                for f in folder.iterdir():
                    shutil.move(f, dr / f.name)
    dump(dr / "manifest.json", {p.name: digest(p) for p in dr.iterdir()})


if __name__ == "__main__":
    with (WORK / "follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
