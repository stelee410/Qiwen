from score import check_io, acceptable
from prepare import STRIDE
import unittest


class Accounting(unittest.TestCase):
    def test_join(self):
        delta = dict(
            unique_requests=320,
            misses=40,
            issued=24,
            useful=18,
            ready=15,
            requested_bytes=STRIDE * 46,
        )
        check_io(delta, True)
        with self.assertRaises(ValueError):
            check_io(delta, False)
        for key, v in dict(
            requested_bytes=STRIDE * 40, ready=20, useful=30, misses=321
        ).items():
            with self.assertRaises(ValueError):
                check_io({**delta, key: v}, True)

    def test_guards(self):
        row = dict(peak=8.0, match=404, total=404, swap_ok=True, disk_ratio=0.95)
        self.assertTrue(acceptable(row))
        for k, v in dict(
            peak=8.001, match=403, swap_ok=False, disk_ratio=0.949
        ).items():
            self.assertFalse(acceptable({**row, k: v}))
