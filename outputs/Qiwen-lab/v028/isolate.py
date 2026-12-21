"""Unlabelled, held-out low-overlap probes with one physical weight file in a fresh working directory."""

import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from analyze import read
from fresh import probes
from run import HERE, WORK, digest, dump


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        shutil.copy(HERE / "first/weights/0.npz", tmp / "brain.npz")
        payload = [q for kind, q, _ in probes() if kind in ("fresh", "foil")]
        res = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(HERE / "replay.py"), "brain.npz"],
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                cwd=tmp,
            )
        )
        assert res["inputs"] == ["brain.npz"] and res["weight"] == digest(
            HERE / "first/weights/0.npz"
        )
    prior = read(HERE / "followup/probe.json")["arms"][0]["plain"]
    same = [
        prior[i]
        for i, r in enumerate(read(HERE / "followup/probes.json"))
        if r[0] in ("fresh", "foil")
    ]
    res["matches"] = {
        k: sum(a[k] == b[k] for a, b in zip(res["answers"], same, strict=True))
        for k in ("action", "key")
    }
    res["queries"] = payload
    dump(HERE / "isolated.json", res)
    print(res["matches"])


if __name__ == "__main__":
    with (WORK / "follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
