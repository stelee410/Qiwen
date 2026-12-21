"""Package the predesignated checkpoint as a research artifact. No persistent deployment."""

import numpy as np
from io292 import read, write, sha
from pathlib import Path
from plastic import Memory
from sleep import SEEDS, ETA
from environment import V3, V4


def build():
    path = Path("formal")
    checkpoint = np.load(path / f"sleep_{ETA}.npy", allow_pickle=False)[0]
    model = Memory.load(V4 / "formal/memory.npz", weights_only=True)
    with np.load(V3 / "semantic.npz") as original:
        np.savez(
            "research.npz",
            adapter=checkpoint,
            original=model.w,
            weights=original["w"],
            **{k: original[k] for k in ("center", "spread", "mean", "proto", "rule")},
        )
    passed = all(s["passed"] for s in read(path / "report.json").values())
    write(
        "research.json",
        dict(
            sha=sha("research.npz"),
            seed=SEEDS.start,
            eta=ETA,
            passed=passed,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    build()
