import unittest
from types import SimpleNamespace as NS
import numpy as np
import mlx.core as mx
from overlap import Pipelined


class Tiny:
    sharding_group = None
    top_k = 8
    norm_topk_prob = True

    def __init__(self):
        state = NS(
            failed=False,
            decoding=True,
            online=True,
            calls=0,
            requested=0,
            misses=0,
            wait=0,
            issued=0,
            used=0,
            ready=0,
            join=0,
        )
        self.seen = []
        self.switch_mlp = NS(
            store=state,
            target=(self, self.gate, 1.0, 2),
            r=NS(execute=self.route, stat=(8, 3, 200, 2, 1, 1, 0)),
            switch=self.switch,
        )

    def gate(self, x):
        return mx.arange(256, dtype=mx.float32).reshape(1, 1, 256) / 64 + x[..., 0:1]

    def shared_expert_gate(self, x):
        return x[..., 0:1]

    def shared_expert(self, x):
        return x * x

    def switch(self, x, ids):
        return x[..., None, :] + ids[..., None].astype(mx.float32)

    def advise(self, pred, k, online):
        self.seen.append(np.asarray(pred))

    def route(self, ids):
        return np.asarray(ids)

    def __call__(self, x):
        # Full evaluation without paging or a second gate.
        p = mx.softmax(self.gate(x), axis=-1, precise=True)
        ids = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]
        s = mx.take_along_axis(p, ids, axis=-1)
        s = s / s.sum(axis=-1, keepdims=True)
        return (self.switch(x, ids) * s[..., None]).sum(axis=-2) + mx.sigmoid(
            self.shared_expert_gate(x)
        ) * self.shared_expert(x)


class Overlap(unittest.TestCase):
    def setUp(self):
        self.m = Tiny()
        self.pipe = Pipelined(self.m)
        self.x = mx.array([[[0.25, 0.75, -1.0]]])

    def test_values_and_stats(self):
        for target in (self.m.switch_mlp.target, None):
            self.m.switch_mlp.target = target
            self.assertTrue(mx.array_equal(self.pipe(self.x), self.m(self.x)).item())
        s = self.m.switch_mlp.store
        self.assertEqual(
            (s.calls, s.issued, s.used, s.misses, len(self.m.seen)), (2, 4, 2, 6, 1)
        )

    def test_prefill_no_predictor(self):
        self.m.switch_mlp.store.decoding = False
        self.assertTrue(mx.array_equal(self.pipe(self.x), self.m(self.x)).item())
        self.assertEqual(self.m.seen, [])

    def test_failed_session(self):
        def bad(ids):
            raise OSError("simulated read error")

        self.m.switch_mlp.r.execute = bad
        with self.assertRaises(OSError):
            self.pipe(self.x)
        with self.assertRaises(RuntimeError):
            self.pipe(self.x)
        mx.synchronize()
