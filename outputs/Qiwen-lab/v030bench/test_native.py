import unittest, os, tempfile
from pathlib import Path
import numpy as np
from prepare import STRIDE, SIZES
from pager import Slots
from native import Route
from allocate import best


class Test(unittest.TestCase):
    def test_plan(self):
        costs = [{2: 5, 3: 1, 4: 0}, {2: 3, 3: 3, 4: 2}]
        self.assertEqual(best(costs, 6), [4, 2])
        with self.assertRaises(ValueError):
            best(costs, 3)

    def test_route(self):
        with tempfile.TemporaryFile() as f:
            f.truncate(256 * STRIDE)
            for k in range(256):
                off = k * STRIDE
                for j, n in enumerate(SIZES):
                    os.pwrite(f.fileno(), bytes([k, j]), off)
                    off += n
            n = 10
            data = [np.empty((n, s), np.uint8) for s in SIZES]
            route = Route(data, 0, n, f.fileno())
            lru = Slots(n)
            rng = np.random.default_rng(30)
            for ids in [
                list(range(n)),
                [90, 0, 90, 4, 0],
                *[rng.integers(0, 32, 8).tolist() for _ in range(32)],
            ]:
                mapped, loads, u = lru.route(ids)
                self.assertEqual(route.route(ids).tolist(), mapped)
                self.assertEqual(list(route.stat)[:2], [u, len(loads)])
                for k, s in zip(ids, mapped, strict=True):
                    for j, a in enumerate(data):
                        self.assertEqual(a[s, :2].tolist(), [k, j])
            for bad in ([256], list(range(n + 1)), [], [1] * 65):
                with self.assertRaises(OSError):
                    route.route(bad)
            f.truncate(0)
            with self.assertRaises(OSError):
                route.route([255])
            with self.assertRaises(OSError):
                route.route([0])
