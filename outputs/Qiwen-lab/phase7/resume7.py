"""Verify and reload a local checkpoint and repeat complete forward passes."""

import hashlib
import json

import mlx.core as mx
import numpy as np

from native7 import HERE, REV, TOKENS, Experiment, usage


def restore(report, mode, rd):
    if report["revision"] != REV:
        raise ValueError("different base model")
    file = HERE / "checks" / f"{mode}-{rd}.npz"
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != report["checkpoints"][file.name]
    ):
        raise ValueError("wrong checkpoint")
    with np.load(file, allow_pickle=False) as f:
        a = np.zeros((2, 256, 512), "f")
        a[:, f["ids"]] = f["a"]
        return tuple(
            mx.array(z, dtype=mx.float32) for z in (a, f["b"], f["w"], f["bias"])
        )


def main():
    report = json.loads((HERE / "school.json").read_text())
    m = Experiment(report["slots"])
    try:
        assert m.chunk == report["chunk"]
        checks = []
        for mode in ("replay", "correct"):
            m.patch.bank = restore(report, mode, 8)
            for i, r in enumerate(report["rows"]):
                got = [m.one(r["q"], order, True)["top"] for order in (0, 1)]
                expected = r["top"][f"130-{mode}-8"]
                if got != expected:
                    raise ValueError((mode, i, got, expected))
                checks.append(
                    {
                        "mode": mode,
                        "index": i,
                        "top": got,
                        "ok": got == [TOKENS[int(r["want"] == "add_task")]] * 2,
                    }
                )
            print(mode, len(checks))
        result = {"usage": usage(), "checked": 2 * len(checks), "results": checks}
        (HERE / "resume.json").write_text(json.dumps(result, indent=2))
    finally:
        m.close()


if __name__ == "__main__":
    main()
