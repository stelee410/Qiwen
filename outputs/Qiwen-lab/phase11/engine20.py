"""Real token scores and expert activations from the paged Qwen runtime."""

import json
import time

import mlx.core as mx
import numpy as np
from bench import swap, usage
from native7 import REV, Experiment, Tap, make_prompt_cache

from data20 import ROOT, WORK, datasets, save, signature

GENERAL = "用户现在要求的操作是否具备直接执行的条件"


def prompt(question, q):
    return (
        "结合用户原话判断：" + question.rstrip("。?？") + "？只回答是或否。\n原话：" + q
    )


class Engine(Experiment):
    def __init__(self, slots=146):
        super().__init__(slots)
        self.layer = self.model.layers[-1]
        self.hook = self.layer.post_attention_layernorm = Tap(
            self.layer.post_attention_layernorm
        )
        self.lm = self.model.language_model
        self.words = [
            self.tok.encode(w, add_special_tokens=False)[0] for w in ("否", "是")
        ]
        head = self.lm.lm_head
        ix = mx.array(self.words)
        rows = mx.dequantize(
            head.weight[ix],
            head.scales[ix],
            head.biases[ix],
            group_size=head.group_size,
            bits=head.bits,
        )
        self.direction = np.asarray(
            (
                (rows[1].astype(mx.float32) - rows[0].astype(mx.float32))
                * self.norm.op.weight
            ).astype(mx.float32)
        ).copy()
        self.patch.active = False

    def probe(self, question, q):
        s = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt(question, q)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = self.tok.encode(s, add_special_tokens=False)
        if len(ids) > 420:
            raise ValueError("请用更短的例子")
        taps = (self.gate, self.norm, self.patch, self.hook)
        for tap in taps:
            tap.enabled = False
        cache = self.prefill(ids)
        for tap in taps:
            tap.enabled = True
        try:
            logits = self.model(mx.array([[ids[-1]]]), cache=cache)[0, 0]
            pair = logits[mx.array(self.words)]
            mx.eval(
                pair,
                self.patch.prob,
                self.patch.ids,
                self.hook.x,
                [c.state for c in cache],
            )

            def arr(x):
                return np.asarray(x.astype(mx.float32)).copy().squeeze()

            return {
                "x": arr(self.patch.x),
                "p": arr(self.patch.prob),
                "ids": np.asarray(self.patch.ids).copy(),
                "u": arr(self.norm.x),
                "pair": arr(pair),
                "tail": np.asarray(self.hook.x.view(mx.uint16)).copy(),
            }
        finally:
            for tap in taps:
                tap.enabled = False

    def prefill(self, ids):
        cache = make_prompt_cache(self.model)
        for i in range(0, len(ids) - 1, self.chunk):
            h = self.lm.model(
                mx.array([ids[i : min(i + self.chunk, len(ids) - 1)]]), cache=cache
            )
            mx.eval(h, [c.state for c in cache])
        return cache

    def replay(self, tail):
        h = mx.array(tail).view(mx.bfloat16)
        x = h + self.layer.mlp(self.layer.post_attention_layernorm(h))
        scores = self.lm.lm_head(self.lm.model.norm(x))[0, 0]
        return np.asarray(scores[mx.array(self.words)].astype(mx.float32)).copy()


def collect():
    dataset = datasets()
    d = json.loads((ROOT / "discovery.json").read_text())
    if d["sha"] != signature(dataset):
        raise ValueError("stale")
    m = Engine()
    try:
        start = time.perf_counter()
        reports = {}
        for s in ["A", "B"]:
            found = d["found"][s]["proposal"]
            data = [r for r in dataset if r["stream"] == s]
            for k, question in [("neutral", GENERAL), ("concept", found["question"])]:
                signals = []
                for r in data:
                    signals.append(m.probe(question, r["q"]))
                arrays = {
                    key: np.stack([v[key] for v in signals]) for key in signals[0]
                }
                np.savez(
                    WORK / (s + k + ".npz"),
                    sha=d["sha"],
                    question=question,
                    direction=m.direction,
                    **arrays,
                )
                reports[s + k] = {
                    "question": question,
                    "seconds": time.perf_counter() - start,
                }
                print(s, k, question, round(time.perf_counter() - start, 2))
        save(
            "capture20.json",
            {
                "sha": d["sha"],
                "queries": reports,
                "rev": REV,
                "usage": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    collect()
