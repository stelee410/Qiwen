"""New 9B holdout. Verify selective activation, explicit overrides, and post-task switching."""

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase2"))
from cases import rule
from common import api, cmd, digest9, q9, save, server, verify
from evaluate import controls
from sustained import lifetime
from tooltest import call

from dataset import cases, eligible
from experiment import scoped


def run():
    verify(q9)
    m = json.loads(Path("fit.json").read_text())
    a = Path("paired.gguf").resolve()
    assert (
        digest9 == m["base_sha"]
        and hashlib.sha256(a.read_bytes()).hexdigest() == m["sha256"]
    )
    flags = cmd.copy()
    flags[2] = str(q9)
    flags += [
        "--load-mode",
        "none",
        "--lora",
        str(a),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    data = {
        "tasks": cases(),
        "sha256": m["sha256"],
        "results": {},
        "enabled": [],
        "math": {},
    }
    start = time.monotonic()
    with server(flags, {}, "/health") as (p, _, pid):
        assert Path(api(p, "/lora-adapters")[0]["path"]) == a
        data["math"]["base"] = controls(p, True)
        data["math"]["repeat"] = controls(p, True)
        for name in ["base", "scoped", "rule"]:
            group = []
            for i, row in enumerate(data["tasks"]):
                active = name == "scoped" and eligible(row[1])
                if name == "scoped":
                    data["enabled"].append(active)
                pair = []
                for rev in [False, True]:
                    with scoped(p, active):
                        pair.append(call(p, row, rev, rule if name == "rule" else ""))
                group.append(pair)
                if i % 15 == 14:
                    print(name, i + 1, round(time.monotonic() - start, 1), flush=True)
            data["results"][name] = group
            if name == "scoped":
                assert not api(p, "/lora-adapters")[0]["scale"]
                data["math"]["after"] = controls(p, True)
            data["peak_mib"] = lifetime(pid)
            save("holdout.json", data)
            print(name, sum(all(o["hit"] for o in pair) for pair in group), flush=True)


if __name__ == "__main__":
    run()
