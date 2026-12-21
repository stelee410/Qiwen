"""Read last-MoE states or insert rank-one residuals only for a tool suffix."""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from bench import MODEL, REV, load_model, load_tokenizer, make_prompt_cache, usage
from pager import Store, install

from lesson import dataset, prompt

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "work/phase7"
TOKENS = [6536, 11836]


class Tap:
    def __init__(self, op):
        self.op = op
        self.enabled = False

    def __call__(self, x, *args, **kw):
        y = self.op(x, *args, **kw)
        if self.enabled:
            self.x = x
            self.y = y
        return y


class Patch(Tap):
    def __init__(self, op, gate):
        super().__init__(op)
        self.gate = gate
        self.bank = None
        self.active = False

    def __call__(self, x, *args, **kw):
        y = super().__call__(x, *args, **kw)
        if not self.enabled:
            return y
        assert x.shape == (1, 1, 8, 1, 512)
        g = mx.softmax(self.gate.y, axis=-1, precise=True)
        ids = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
        p = mx.take_along_axis(g, ids, axis=-1)
        self.prob = (p / p.sum(axis=-1, keepdims=True)).reshape(8)
        self.ids = ids.reshape(8)
        if not self.active:
            return y
        # Original expert IDs, independent of the pager's recyclable slots.
        a, b, w, bias = self.bank
        route = (self.gate.x.reshape(-1).astype(mx.float32) @ w + bias < 0).astype(
            mx.int32
        )
        self.route = route
        coeff = (x.reshape(8, 512).astype(mx.float32) * a[route, self.ids]).sum(axis=-1)
        return (y + coeff.reshape(1, 1, 8, 1, 1) * b).astype(y.dtype)


class Experiment:
    def __init__(self, slots=0):
        start = time.perf_counter()
        mx.set_cache_limit(64 * 2**20)
        self.tok = load_tokenizer(MODEL)
        for k, z in zip(("add_event", "add_task"), TOKENS):
            assert self.tok.encode(k, add_special_tokens=False) == [698, z]
        self.model, _ = load_model(MODEL, lazy=True)
        self.store = Store(slots) if slots else None
        if slots:
            install(self.model, self.store)
        mx.eval(self.model.parameters())
        lm = self.model.language_model
        layer = self.model.layers[-1].mlp
        assert layer.norm_topk_prob
        switch = layer.switch_mlp.switch if slots else layer.switch_mlp
        self.gate = layer.gate = Tap(layer.gate)
        self.patch = switch.down_proj = Patch(switch.down_proj, self.gate)
        self.norm = lm.model.norm = Tap(lm.model.norm)
        head = lm.lm_head
        ix = mx.array(TOKENS)
        rows = mx.dequantize(
            head.weight[ix],
            head.scales[ix],
            head.biases[ix],
            group_size=head.group_size,
            bits=head.bits,
        )
        self.d = np.asarray(
            (rows[1].astype(mx.float32) - rows[0].astype(mx.float32))
            * self.norm.op.weight
        )
        self.chunk = 16 if slots else 128
        self.load = time.perf_counter() - start

    def close(self):
        if self.store:
            self.store.close()

    def one(self, q, order, active=False):
        ids = prompt(self.tok, q, order)
        assert ids[-1] == 698
        cache = make_prompt_cache(self.model)
        for tap in (self.gate, self.norm, self.patch):
            tap.enabled = False
        for i in range(0, len(ids) - 1, self.chunk):
            h = self.model.language_model.model(
                mx.array([ids[i : min(i + self.chunk, len(ids) - 1)]]), cache=cache
            )
            mx.eval(h, [c.state for c in cache])
        for tap in (self.gate, self.norm, self.patch):
            tap.enabled = True
        self.patch.active = active
        logits = self.model(mx.array([[698]]), cache=cache)[0, 0]
        pair = logits[mx.array(TOKENS)]
        top = mx.argmax(logits)
        mx.eval(pair, top, self.patch.prob, self.patch.ids, [c.state for c in cache])

        def arr(x):
            return np.asarray(x.astype(mx.float32)).copy().squeeze()

        return {
            "x": arr(self.patch.x),
            "p": arr(self.patch.prob),
            "ids": np.asarray(self.patch.ids).copy(),
            "g": arr(self.gate.x),
            "u": arr(self.norm.x),
            "pair": arr(pair),
            "top": top.item(),
            "route": self.patch.route.item() if active else -1,
        }


def extract():
    m = Experiment()
    data = dataset()
    t = time.perf_counter()
    feats = []
    for i, r in enumerate(data):
        for order in (0, 1):
            feats.append(m.one(r["q"], order))
        if i % 20 == 0:
            print(i, round(time.perf_counter() - t, 2), flush=True)
    arrays = {k: np.stack([f[k] for f in feats]) for k in feats[0]}
    np.savez(WORK / "features.npz", **arrays, d=m.d)
    (HERE / "dataset.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    meta = {
        "revision": REV,
        "load_s": m.load,
        "extract_s": time.perf_counter() - t,
        "usage": usage(),
        "experts": len(np.unique(arrays["ids"])),
    }
    print(meta)
    (HERE / "extract.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    extract()
