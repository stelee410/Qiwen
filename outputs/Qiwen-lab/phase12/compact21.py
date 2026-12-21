"""One bounded attention/recurrent prefix. No per-person KV caches."""

import json
import sys
import time

import mlx.core as mx
from bench import swap, usage
from discover import generate
from engine20 import Engine, make_prompt_cache
from native20 import Overlay

from samples21 import ROOT, exam, lesson


def clone(x):
    if isinstance(x, mx.array):
        return mx.array(x)
    if isinstance(x, tuple):
        return tuple(clone(y) for y in x)
    if isinstance(x, list):
        return [clone(y) for y in x]
    return x


class Compact(Engine):
    def __init__(self, slots=128):
        super().__init__(slots)
        self.chunk = min(16, slots // 8)
        self.prefix = None
        self.reused = 0

    def fixed_prompt(self, ids):
        # Stop before the end of the fixed system instruction. Never cache the exercise itself.
        boundary = ids.index(self.tok.convert_tokens_to_ids("<|im_end|>"))
        return self.prefill(ids, min(384, boundary))

    def prefill(self, ids, limit=32):
        cache = make_prompt_cache(self.model)
        start = 0
        end = len(ids) - 1
        size = min((end // self.chunk) * self.chunk, (limit // self.chunk) * self.chunk)
        if self.prefix is not None and self.prefix[0] == ids[:size] and size:
            for current, state in zip(cache, self.prefix[1], strict=True):
                current.state = clone(state)
            start = size
            self.reused += size
        else:
            self.prefix = None
        for i in range(start, end, self.chunk):
            h = self.lm.model(
                mx.array([ids[i : min(i + self.chunk, end)]]), cache=cache
            )
            mx.eval(h, [c.state for c in cache])
            if i + self.chunk == size:
                self.prefix = (ids[:size], [clone(c.state) for c in cache])
                mx.eval(self.prefix[1])
        return cache

    def close(self):
        self.prefix = None
        super().close()


class Scoped(Overlay):
    def set(self, weights):
        self.m.prefix = None
        super().set(weights)


def benchmark(mode):
    raw = mode.startswith("base")
    slots = int(mode[4:])
    m = Engine(slots) if raw else Compact(slots)
    data = json.loads((ROOT / "outcomes.json").read_text())["results"]
    try:
        k = "B"
        prompt = data[k]["decision"]["idea"]["question"]
        rows = [r for part in lesson(k) for r in part] + exam(k)
        readings = []
        for run in range(2):
            m.prefix = None
            start = time.perf_counter()
            state = m.store.stats()
            scores = [m.probe(prompt, r["q"])["pair"].tolist() for r in rows]
            readings.append(
                {
                    "seconds": time.perf_counter() - start,
                    "reused": getattr(m, "reused", 0),
                    "requested": m.store.stats()["requested_bytes"]
                    - state["requested_bytes"],
                    "scores": scores,
                }
            )
            m.reused = 0
        ticks = []
        text = generate(
            m,
            [
                {
                    "role": "user",
                    "content": "请用中文详细解释端侧模型的记忆、知识和技能三个概念，至少写五百字。",
                }
            ],
            96,
            lambda _: ticks.append(time.perf_counter()),
        )
        result = {
            "mode": mode,
            "steps": readings,
            "text": text,
            "tokens": len(ticks),
            "tps": (len(ticks) - 1) / (ticks[-1] - ticks[0]),
            "memory": usage(),
            "swap": swap(),
        }
        (ROOT / (mode + ".json")).write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )
        print(
            mode,
            [round(r["seconds"], 2) for r in readings],
            result["tps"],
            result["memory"]["peak_physical"] / 2**30,
        )
    finally:
        m.close()


if __name__ == "__main__":
    benchmark(sys.argv[1])
