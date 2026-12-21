"""One fresh process per arm. No activation cache, examples or prior dialog in inference."""

import json
import os
import sys
import time

from bench import REV, usage

from capture22 import read
from dataset22 import ROOT, digest
from plastic22 import Brain, metrics, restore, save


def reboot(arm):
    if arm not in ("B", "C"):
        raise ValueError("B or C")
    rows = read()
    tag = digest(rows)
    m = Brain()
    start = time.monotonic()
    try:
        report = {
            "pid": os.getpid(),
            "dataset": tag,
            "arm": arm,
            "rev": REV,
            "source": 0,
        }
        if arm == "C":
            manifest = json.loads((ROOT / "manifest.json").read_text())
            t = manifest["selected"]
            a = restore(ROOT / "consolidated.npz", manifest["checksum"], tag, t)
            m.use(a)
            report.update(source=t, checksum=manifest["checksum"])
        for name in ["transfer", "guard", "final"]:
            pairs = m.full(rows[name])
            report[name] = metrics(rows[name], pairs)
            print("fresh", arm, name, report[name]["hits"])
        report.update(memory=usage(), seconds=time.monotonic() - start)
        save(ROOT / f"reboot_{arm}.json", report)
    finally:
        m.close()


if __name__ == "__main__":
    reboot(sys.argv[1])
