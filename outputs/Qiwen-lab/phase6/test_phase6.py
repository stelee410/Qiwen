import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.switch_layers import SwitchGLU

from pager import Paged, Slots, Store
from prepare import FIELDS, LAYERS, STRIDE, N


class Tests(unittest.TestCase):
    def test_pin(self):
        s = Slots(3)
        self.assertEqual(
            s.route([11, 11, 12, 13]), ([0, 0, 1, 2], [(11, 0), (12, 1), (13, 2)], 3)
        )
        self.assertEqual(s.route([14, 11, 13]), ([1, 0, 2], [(14, 1)], 3))
        with self.assertRaises(ValueError):
            s.route([1, 2, 3, 4])

    def test_mlx(self):
        # Match the full 2048x512 switch against paging with evictions.
        mx.random.seed(42)

        def make():
            m = SwitchGLU(2048, 512, N)
            nn.quantize(m, group_size=64, bits=4)
            m.set_dtype(mx.bfloat16)
            return m

        base = make()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stub.bin"
            with path.open("wb") as file:
                file.truncate(STRIDE * N * LAYERS)
                file.seek(STRIDE * N * 2)
                data = []
                for p, k, shape, t in FIELDS:
                    proj = getattr(base, p)
                    a = getattr(proj, k)
                    if t == "U32":
                        a = mx.random.randint(0, 2**30, shape=a.shape, dtype=mx.uint32)
                    else:
                        a = (mx.random.normal(a.shape) * 0.001).astype(mx.bfloat16)
                    setattr(proj, k, a)
                    data.append(np.asarray(a[:16].view(mx.uint16)))
                for row in range(16):
                    for buf in data:
                        file.write(buf[row])
            store = Store(8, path)
            try:
                paged = Paged(make(), 2, store)
                x = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
                for start in (0, 5, 8, 1, 1, 0):
                    ids = mx.arange(start, start + 8, dtype=mx.uint32).reshape(1, 1, 8)
                    expected = base(x, ids)
                    actual = paged(x, ids)
                    self.assertTrue(mx.array_equal(actual, expected).item())
                    self.assertTrue(mx.any(actual != 0).item())
                self.assertEqual(store.misses, 24)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
