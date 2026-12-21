"""Verify actual bytes through transfers, speculation and eviction."""

import os, tempfile, unittest, errno
import numpy as np
from prepare import SIZES, STRIDE
from schedule import Route, lib


class Shared(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryFile()
        self.addCleanup(f.close)
        self.fd = f.fileno()
        f.truncate(512 * STRIDE)
        self.extent = 136
        self.pool = [np.empty((self.extent, n), np.uint8) for n in SIZES]
        self.routes = []
        for i, cap, off in [(0, 68, 0), (1, 64, 70)]:
            r = Route(self.pool, i, cap, self.fd, off, self.extent, True)
            self.addCleanup(r.free)
            self.routes.append(r)
            for k in range(88):
                pos = (256 * i + k) * STRIDE
                for j, n in enumerate(SIZES):
                    os.pwrite(self.fd, bytes([i, k, j]), pos)
                    os.pwrite(self.fd, bytes([j, k, i]), pos + n - 3)
                    pos += n

    def check(self, i, ids):
        mapped = self.routes[i].execute(ids)
        for k, s in zip(ids, mapped, strict=True):
            self.assertTrue(0 <= s < self.extent)
            for j, b in enumerate(self.pool):
                self.assertEqual(b[s, :3].tolist(), [i, k, j])
                self.assertEqual(b[s, -3:].tolist(), [j, k, i])

    def test_transfer(self):
        a, b = self.routes
        for i in [0, 1]:
            self.check(i, list(range(64)))
        self.check(0, [64, 65, 66, 67])
        for t in range(50):
            src, dst = (a, b) if t % 2 == 0 else (b, a)
            for _ in range(4):
                self.assertEqual(lib.move_slot(src.ctx, dst.ctx), 0)
            self.assertEqual(lib.move_slot(src.ctx, dst.ctx), errno.EINVAL)
            for i, r in enumerate(self.routes):
                ids = [(t * 11 + k) % 88 for k in range(8)]
                r.predict(ids[:2])
                self.check(i, ids)

    def test_barrier(self):
        a, b = self.routes
        b.predict([3, 4])
        self.assertEqual(lib.move_slot(a.ctx, b.ctx), errno.EBUSY)
        self.check(1, [3, 4])
        self.assertEqual(lib.move_slot(a.ctx, b.ctx), 0)
        with self.assertRaises(ValueError):
            Route(self.pool, 1, 64, self.fd, 71, self.extent)
