"""Train and evaluate native expert deltas in one memory-bounded MLX process."""

import json
import time

import mlx.core as mx
import numpy as np
from bench import swap, usage

from learn7 import blank, curriculum, export, load, update
from native7 import HERE, REV, TOKENS, WORK, Experiment, Tap, dataset
from validate7 import summarize


def bank(f, s):
    a, w, bias = s
    full = np.zeros((2, 256, 512), "f")
    full[:, f["idx"]] = a.reshape(2, -1, 512)
    return tuple(mx.array(v, dtype=mx.float32) for v in (full, f["b"], w, bias))


def run():
    start = time.perf_counter()
    sw = swap()
    m = Experiment(146)
    try:
        lm = m.model.language_model
        layer = m.model.layers[-1]
        hook = layer.post_attention_layernorm = Tap(layer.post_attention_layernorm)
        hook.enabled = True

        def decide(h, adapter):
            # This boundary is before the only trainable operation.
            m.patch.active = adapter is not None
            m.patch.bank = adapter
            out = h + layer.mlp(layer.post_attention_layernorm(h))
            logits = lm.lm_head(lm.model.norm(out))
            return mx.argmax(logits[0, 0]).item()

        training = dataset()[:128]
        feats = []
        saved = []
        for i, r in enumerate(training):
            for order in (0, 1):
                feats.append(m.one(r["q"], order))
                saved.append(hook.x)
            if (i + 1) % 32 == 0:
                print("lessons", i + 1, time.perf_counter() - start)
        np.savez(
            WORK / "school.npz",
            d=m.d,
            **{k: np.stack([v[k] for v in feats]) for k in feats[0]},
        )
        del feats
        f = load(True)
        collected = time.perf_counter() - start
        banks = {"0": None}
        feedback = {}
        digests = {}
        dest = HERE / "checks"
        dest.mkdir(exist_ok=True)
        for seed in range(130, 135):
            plan = curriculum(seed)
            for mode in (
                "replay",
                "correct",
                "latest",
                "repeat",
                "joint",
                "refit",
                "wrong",
            ):
                state = blank(f)
                seen = []
                prev = None
                key = f"{seed}-{mode}"
                feedback[key] = []
                for n, idx in enumerate(plan, 1):
                    if mode == "repeat":
                        idx = plan[0]
                    if mode == "correct":
                        # Ask for a correction on a missed or inconsistent pair only.
                        wrong = []
                        for j in idx[::2]:
                            predicted = [decide(saved[z], prev) for z in (j, j + 1)]
                            if predicted != [TOKENS[int(f["y"][j] > 0)]] * 2:
                                wrong.extend([j, j + 1])
                        idx = np.array(wrong, dtype=int)
                    feedback[key].append((idx[::2] // 2).tolist())
                    seen.extend(idx)
                    if mode == "refit":
                        state = blank(f)
                    rows = (
                        idx
                        if mode in ("repeat", "latest")
                        else np.array(seen, dtype=int)
                    )
                    if len(idx):
                        state = update(
                            f,
                            state,
                            rows,
                            joint=mode == "joint",
                            reverse=mode == "wrong",
                        )
                    if mode in ("replay", "correct") or n == 8:
                        prev = bank(f, state)
                        banks[f"{key}-{n}"] = prev
                        if seed == 130 and mode in ("replay", "correct"):
                            path = dest / f"{mode}-{n}.npz"
                            digests[path.name] = export(f, state, path)
            print("learned", seed, time.perf_counter() - start)
        learned = time.perf_counter() - start
        rows = []
        for i, r in enumerate(dataset()[128:]):
            row = dict(**r, top={k: [] for k in banks})
            for order in (0, 1):
                ref = m.one(r["q"], order)
                h = hook.x
                for key, b in banks.items():
                    row["top"][key].append(decide(h, b))
                if decide(h, None) != ref["top"] or row["top"]["0"][-1] != ref["top"]:
                    raise AssertionError("base changed")
            rows.append(row)
            if (i + 1) % 10 == 0:
                print("exam", i + 1, time.perf_counter() - start)
        report = {
            "revision": REV,
            "chunk": m.chunk,
            "slots": m.store.count,
            "usage": usage(),
            "io": m.store.stats(),
            "swap_before": sw,
            "swap_after": swap(),
            "seconds": {
                "extract": collected,
                "learn": learned - collected,
                "exam": time.perf_counter() - start - learned,
            },
            "rollback": 160,
            "checkpoints": digests,
            "summary": summarize(rows),
            "feedback": feedback,
            "rows": rows,
        }
        (HERE / "school.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        print(report["usage"])
    finally:
        m.close()


if __name__ == "__main__":
    run()
