"""Verify a preselected run after restart and isolate two failure sources."""

import json

import numpy as np
from bench import usage

from trials import grade
from weights import HERE, INITIAL, Runtime, bank, decode, train


def diagnostic(rt, state):
    # Oracle access to scene labels is strictly post-evaluation, not deployable.
    a, w, b = state
    forced = [bank((a, w * 0, bias)) for bias in (1.0, -1.0)]
    out = {}
    for split in ("old_exam", "new_exam"):
        hits = 0
        routed = 0
        for i in rt.groups[split]:
            dom = int(rt.rows[i]["domain"] == "B")
            x = rt.raw["g"][2 * i : 2 * i + 2]
            routed += int(np.all(((x @ w + b) < 0) == dom))
            hits += int(rt.correct(i, rt.one(i, forced[dom])))
        out[split] = {"scene_both": routed, "oracle_passed": hits}
    return out


def main():
    log = json.loads((HERE / "trials.json").read_text())
    rt = Runtime()
    try:
        result = {"initial": diagnostic(rt, INITIAL), "runs": []}
        for row in log["trials"]:
            state = INITIAL
            samples = []
            for start in range(0, 24, 6):
                samples.extend(rt.example(i) for i in row["ids"][start : start + 6])
                state = train(state, [rt.anchor, *samples])
            raw = grade(rt, state)
            tag = f"{row['mode']}-{row['seed']}"
            final = decode((HERE / "snapshots" / (tag + ".npz")).read_bytes())
            result["runs"].append(
                {
                    "tag": tag,
                    "mode": row["mode"],
                    "no_gate": raw,
                    "diagnostic": diagnostic(rt, final),
                }
            )
            print(tag)
        # Fresh prompts, model and paged state. No stored prefix activations.
        tag = "paired-170"
        row = next(
            r for r in log["trials"] if r["mode"] == "paired" and r["seed"] == 170
        )
        rt.m.patch.bank = bank(
            decode((HERE / "snapshots" / (tag + ".npz")).read_bytes())
        )
        checked = 0
        for split in ("old_exam", "new_exam"):
            for i, expected in zip(
                rt.groups[split], row["final"][split]["pairs"], strict=True
            ):
                pair = [rt.m.one(rt.rows[i]["q"], o, True)["top"] for o in (0, 1)]
                if pair != expected:
                    raise AssertionError((i, pair, expected))
                checked += 2
            print("verified", checked)
        result.update(reloaded=tag, checked=checked, usage=usage())
        (HERE / "verify.json").write_text(json.dumps(result))
    finally:
        rt.close()


if __name__ == "__main__":
    main()
