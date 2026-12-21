"""Run real native down projections, normalisation and full-vocabulary argmax."""

import argparse
import hashlib
import json
import time

import mlx.core as mx
import numpy as np
from bench import swap
from prepare import REV

from native7 import HERE, TOKENS, Experiment, Tap, dataset, usage


def read_bank(i):
    path = HERE / f"r{i}.npz"
    sha = json.loads((HERE / "history.json").read_text())[0]["runs"]["replay"][i][
        "sha256"
    ]
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("checkpoint digest")
    with np.load(path, allow_pickle=False) as f:
        a = np.zeros((2, 256, 512), "f")
        a[:, f["ids"]] = f["a"]
        return tuple(mx.array(v) for v in (a, f["b"], f["w"], f["bias"]))


def summarize(rows):
    out = {}
    for rd in rows[0]["top"]:
        correct = []
        disagree = 0
        foreign = 0
        for row in rows:
            pair = row["top"][rd]
            correct.append(pair == [TOKENS[int(row["want"] == "add_task")]] * 2)
            disagree += int(pair[0] != pair[1])
            foreign += sum(x not in TOKENS for x in pair)
        out[rd] = {
            "correct": sum(correct),
            "known": sum(correct[:32]),
            "novel": sum(correct[32:48]),
            "transfer": sum(correct[48:]),
            "A": sum(hit for hit, r in zip(correct, rows) if r["domain"] == "A"),
            "disagree": disagree,
            "foreign": foreign,
        }
    return out


def run(mode):
    before = swap()
    m = Experiment(146 if mode == "paged" else 0)
    m.chunk = 128 if mode == "resident" else 16
    rounds = list(range(1, 9)) if mode == "resident" else [8]
    banks = {i: read_bank(i) for i in rounds}
    lm = m.model.language_model
    layer = m.model.layers[-1]
    hook = layer.post_attention_layernorm = Tap(layer.post_attention_layernorm)
    hook.enabled = True
    rows = []
    start = time.perf_counter()
    try:
        for i, r in enumerate(dataset()[128:]):
            row = dict(**r, top={str(k): [] for k in [0, *rounds]}, route=[])
            for order in (0, 1):
                # Cache only the final decision's frozen input to native MoE.
                ref = m.one(r["q"], order)
                row["top"]["0"].append(ref["top"])

                def decide():
                    out = hook.x + layer.mlp(hook.y)
                    logits = lm.lm_head(lm.model.norm(out))
                    return mx.argmax(logits[0, 0]).item()

                for rd, bank in banks.items():
                    m.patch.bank = bank
                    m.patch.active = True
                    row["top"][str(rd)].append(decide())
                row["route"].append(m.patch.route.item())
                m.patch.active = False
                if decide() != ref["top"]:
                    raise AssertionError("failed rollback")
            rows.append(row)
            if (i + 1) % 10 == 0:
                print(mode, i + 1, round(time.perf_counter() - start, 1), flush=True)
        meta = {
            "mode": mode,
            "revision": REV,
            "chunk": m.chunk,
            "load_s": m.load,
            "elapsed_s": time.perf_counter() - start,
            "usage": usage(),
            "swap_before": before,
            "swap_after": swap(),
            "rollback": len(rows) * 2,
            "io": m.store.stats() if m.store else {},
            "summary": summarize(rows),
            "rows": rows,
        }
        print(meta["summary"], meta["usage"])
        (HERE / f"{mode}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2)
        )
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["resident", "matched", "paged"])
    run(parser.parse_args().mode)
