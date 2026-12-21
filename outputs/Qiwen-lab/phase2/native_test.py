"""Re-evaluate the same inert tool interface without any letter mappings or hints."""

import fcntl
import hashlib
from pathlib import Path

from audit import read
from common import ROOT, cmd, digest, model, save, server, verify
from evaluate import controls, set_mode
from tooltest import call, tasks


def run():
    verify(model)
    meta = read("native-train.json")
    assert meta["base_sha"] == digest
    files = []
    for key in ["direct", "inverse"]:
        row = meta["models"][key]
        p = Path(row["file"]).resolve()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
        files.append(str(p))
    flags = cmd + [
        "--lora",
        ",".join(files),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    data = {"tasks": tasks(), "results": {}, "math": {}}
    with server(flags, {}, "/health") as (port, _, _):
        for tag, mode in [("direct", "first"), ("inverse", "second"), ("off", "off")]:
            set_mode(port, mode)
            group = []
            for i, row in enumerate(data["tasks"]):
                g, q, _gold, a, d, t = row
                if tag == "inverse" and g == "dated":
                    row = g, q, "add_event", a, d, t
                group.append([call(port, row, r, "") for r in (False, True)])
                if i % 10 == 9:
                    print(tag, i + 1, flush=True)
            data["results"][tag] = group
            data["math"][tag] = controls(port, True)
            save("native-test.json", data)


if __name__ == "__main__":
    with (ROOT / "work/follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
