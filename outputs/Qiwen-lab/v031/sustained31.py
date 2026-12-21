"""Independent v0.15 sustained regression, 8-token prefill, up to 512 outputs."""

import sys, json
from pathlib import Path
from bench import PROMPTS
import driver
from score import metrics, load, sha, check, check_io, swap, acceptable


def prompts(tok, suite):
    assert suite == "sustained"
    for i, text in enumerate(PROMPTS):
        raw = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        yield "sustained" + str(i), tok.encode(raw, add_special_tokens=False), 512, None


def run(folder, mode):
    driver.tasks = prompts
    p = folder / ("long_" + mode + ".json")
    driver.run(p, mode, "sustained")
    d = load(p)
    d["sustained"] = sha(__file__)
    p.write_text(json.dumps(d, ensure_ascii=False))


def audit(folder):
    old = load("../phase6/sustained/resident.json")
    ref = load(folder / "long_resident.json")
    check(old["chunk"] == 8 and old["revision"] == ref["revision"], "legacy model")
    results = {}
    for mode in ["resident", "gpu", "sync"]:
        d = load(folder / ("long_" + mode + ".json"))
        check(
            d["mode"] == mode
            and d["sustained"] == sha(__file__)
            and d["source"] == load(folder / "gpu1.json")["source"],
            "long source",
        )
        check(
            d["policy"] == ref["policy"]
            and d["counts"] == ref["counts"]
            and d["chunk"] == 8,
            "long config",
        )
        match = total = 0
        for r, r0, s, p in zip(
            d["runs"], ref["runs"], old["runs"], PROMPTS, strict=True
        ):
            check(
                s["question"] == p
                and r["prompt"] == r0["prompt"]
                and len(r["prompt"]) == s["prompt_tokens"],
                "long input",
            )
            check(
                len(r["latency"]) == len(r["ids"]) - 1 and r0["ids"] == s["ids"],
                "long regression",
            )
            total += len(s["ids"])
            match += sum(a == b for a, b in zip(r["ids"], s["ids"], strict=True))
            if mode != "resident":
                check_io(r["decode"], mode == "gpu")
                check_io(r["prefill"], False)
        result = dict(
            **metrics([d]),
            match=match,
            total=total,
            swap_ok=swap(d["swap1"]) <= swap(d["swap0"]),
        )
        result["valid"] = acceptable(result) if mode != "resident" else match == total
        results[mode] = result
    (folder / "sustained.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2] == "audit":
        audit(folder)
    else:
        run(folder, sys.argv[2])
