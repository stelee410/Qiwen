"""Offline consistency checks for the phase-2 artifacts. No model or third-party imports."""

import hashlib
import itertools
import re
from pathlib import Path

from audit import main, read

sha = {
    "4": "81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490",
    "9": "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d",
}
limits = {
    "default": (8192, 32),
    "cp1": (8192, 1),
    "mid": (1024, 1),
    "small": (512, 1),
    "cold": (0, 0),
}


def check_memory():
    for folder, count, expected in [("long", 12, 80), ("runs", 30, 40)]:
        paths = sorted(Path(folder).glob("*.json"))
        assert len(paths) == count, (folder, len(paths))
        inputs = {}
        for path in paths:
            r = read(path)
            size, tag, run = path.stem.split("-")
            assert r["label"] == tag and r["rep"] == int(run)
            assert r.get("digest", r.get("model")) == sha[size]
            if size == "9":
                assert r["load_mode"] == "none"
                assert r.get("launch_peak", r.get("init")) > 5000
            if folder == "runs":
                assert (r["cap"], r["cp"]) == limits[tag]
            else:
                assert r["launch_peak"] <= r["first_peak"] <= r["peak"]
            assert len(r["events"]) == expected
            if folder == "long":
                assert r["peak"] >= max(e["mib"] for e in r["events"])
            seq = []
            for e in r["events"]:
                seq.append((e["role"], e["index"], e["gold"]))
                assert 0 < e["first_ms"] <= e["total_ms"]
                if e["role"] == "cut":
                    assert e["interrupted"] and e["tokens"] == 4
                else:
                    assert not e["interrupted"]
                    assert e["ok"] == (
                        list(map(int, re.findall(r"\d+", e["answer"]))) == e["gold"]
                    )
            assert seq == inputs.setdefault(run, seq)
    series = read("soak.json")
    assert series[-1]["seconds"] >= 1800 and len(series) >= 31
    assert all(a["seconds"] < b["seconds"] for a, b in itertools.pairwise(series))
    print(
        "42 memory runs, 2160 streaming responses and 30 minutes of residency verified."
    )


def check_weights():
    seen = set()
    for name in ["transfer", "fresh"]:
        t = read(name + ".json")
        assert len(t["runs"]) == (13 if name == "fresh" else 12)
        assert t["models"] == read(
            "replay-train.json" if name == "fresh" else "train.json"
        )
        assert t["models"]["base_sha"] == sha["4"]
        questions = {row[1] for row in t["cases"]}
        assert len(questions) == 200 and not seen.intersection(questions)
        seen.update(questions)
        for i, (g, q, y) in enumerate(t["cases"]):
            assert (g == "dated") == (i % 2 == 0)
            assert y == int(g in ["dated", "force_todo"])
        for k, v in t["runs"].items():
            assert len(v["answers"]) == 200 and all(len(a) == 2 for a in v["answers"])
            if k in (
                "base",
                "previous",
                "personal",
                "corrected",
                "rollback",
                "restart",
            ):
                assert len(v["arithmetic"]) == 100
    native = read("native-test.json")
    assert read("native-train.json")["base_sha"] == sha["4"]
    assert set(native["results"]) == set(native["math"]) == {"direct", "inverse", "off"}
    assert all(len(v) == 100 for v in native["math"].values())
    tools = read("tools.json")
    assert set(tools["results"]) == {"base", "personal", "replay", "rule", "both"}
    assert not seen.intersection(r[1] for r in tools["tasks"])
    for f in ["train", "replay-train", "native-train"]:
        data = read(f + ".json")
        rows = (
            data["models"]
            if "models" in data
            else {k: data[k] for k in ["original", "reversed"]}
        )
        for m in rows.values():
            buf = Path(m["file"]).read_bytes()
            assert buf[:4] == b"GGUF" and hashlib.sha256(buf).hexdigest() == m["sha256"]
    print(
        "6 adapters, 10000 paired-task responses and 800 structured responses verified."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    main()
    check_memory()
    check_weights()
