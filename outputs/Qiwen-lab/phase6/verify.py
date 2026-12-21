"""Audit measured files and expert records without bringing up a model."""

import os
from pathlib import Path

from prepare import FIELDS, LAYERS, PACK, STRIDE, N, headers, layout
from report import read


def records():
    table = iter(layout(headers()))
    with PACK.open("rb") as packed:
        for layer in range(LAYERS):
            tensors = [next(table) for _ in FIELDS]
            for e in (0, (layer * 97 + 123) % N, N - 1):
                packed.seek((layer * N + e) * STRIDE)
                for p, offset, size, s in tensors:
                    with p.open("rb") as f:
                        assert os.pread(f.fileno(), s, offset + e * s) == packed.read(s)
    print("Verified 120 records against all nine source tensors per expert")


def results():
    for folder in (Path("."), Path("sustained"), Path("compact")):
        ref = read(folder / "resident.json")
        for p in [
            folder / "sync.json",
            *[
                folder / f"paged{i}.json"
                for i in (
                    [4, 6, 8, 12, 16] if folder.name == "compact" else [8, 12, 16]
                )
            ],
        ]:
            run = read(p)
            assert run["within_target"] is not False
            for key in ("tokens", "chunk", "revision", "versions"):
                assert run[key] == ref[key]
            for a, b in zip(run["runs"], ref["runs"], strict=True):
                assert a["ids"] == b["ids"] and a["question"] == b["question"]
                if run["slots"]:
                    d = a["decode"]
                    assert run["nocache"]
                    assert d["unique_requests"] == a["decode_tokens"] * 320
                    assert d["misses"] * STRIDE == d["requested_bytes"]
                    assert d["disk_read"] > 0
                    ratio = d["disk_read"] / d["requested_bytes"]
                    # F_NOCACHE is advisory. Flag, never silently equate the counters.
                    if abs(1 - ratio) > 0.01:
                        print(f"Warning: {p} {a['task']} disk/requested={ratio:.2%}")
        print(
            "Verified", folder, sum(len(r["ids"]) for r in ref["runs"]), "IDs per case"
        )


if __name__ == "__main__":
    records()
    results()
