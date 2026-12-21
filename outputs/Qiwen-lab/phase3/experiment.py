"""Single-slot scoped LoRA. Tools are declarations only. No actions are executed."""

import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase2"))
from cases import rule
from common import api, cmd, digest, model, save, server, verify
from evaluate import controls
from tooltest import call

from dataset import holdout


@contextmanager
def scoped(p, enabled):
    def switch(active):
        if not api(p, "/lora-adapters", [{"id": 0, "scale": int(active)}])["success"]:
            raise RuntimeError("adapter switch failed")

    switch(enabled)
    try:
        yield
    finally:
        switch(False)


def run():
    verify(model)
    meta = json.loads(Path("fit.json").read_text())
    a = Path("paired.gguf").resolve()
    assert (
        meta["base_sha"] == digest
        and meta["sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    )
    flags = cmd + [
        "--lora",
        str(a),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    data = {"tasks": holdout(), "sha256": meta["sha256"], "math": {}, "results": {}}
    start = time.monotonic()
    with server(flags, {}, "/health") as (p, _, _):
        assert Path(api(p, "/lora-adapters")[0]["path"]) == a
        data["math"]["base"] = controls(p, True)
        for name, active, hint in [
            ("base", False, ""),
            ("paired", True, ""),
            ("rule", False, rule),
            ("paired_rule", True, rule),
        ]:
            out = []
            for i, row in enumerate(data["tasks"]):
                pair = []
                for rev in (False, True):
                    with scoped(p, active):
                        pair.append(call(p, row, rev, hint))
                out.append(pair)
                if (i + 1) % 20 == 0:
                    print(name, i + 1, round(time.monotonic() - start, 1), flush=True)
            data["results"][name] = out
            if name == "paired":
                data["math"]["scoped"] = controls(p, True)
                with scoped(p, True):
                    data["math"]["always"] = controls(p, True)
                try:
                    with scoped(p, True):
                        raise InterruptedError
                except InterruptedError:
                    pass
                assert not api(p, "/lora-adapters")[0]["scale"]
            save("holdout.json", data)
            print(name, sum(all(o["hit"] for o in pair) for pair in out), flush=True)
        data["rollback"] = [
            [call(p, row, rev, "") for rev in (False, True)]
            for row in data["tasks"][:10]
        ]
    with server(flags, {}, "/health") as (p, _, _):
        with scoped(p, True):
            data["restart"] = [
                [call(p, row, rev, "") for rev in (False, True)]
                for row in data["tasks"][:10]
            ]
    save("holdout.json", data)


if __name__ == "__main__":
    run()
