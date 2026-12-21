"""Speculation must have no effect on logical LRU or expert bytes."""

import os, unittest, tempfile
import numpy as np
from adaptive import Route, lib
from pager import Slots
from prepare import SIZES, STRIDE


class Paging(unittest.TestCase):
    def setUp(self):
        fd = tempfile.TemporaryFile()
        self.addCleanup(fd.close)
        self.fd = fd.fileno()
        fd.truncate(256 * STRIDE)
        for i in range(32):
            offset = i * STRIDE
            for j, n in enumerate(SIZES):
                os.pwrite(self.fd, bytes([i, j]), offset)
                os.pwrite(self.fd, bytes([j, i]), offset + n - 2)
                offset += n
        self.a = [np.empty((10, n), np.uint8) for n in SIZES]
        self.r = Route(self.a, 0, 8, self.fd)
        self.addCleanup(self.r.free)

    def check_bytes(self, ids, mapped):
        self.assertEqual(len(set(ids)), len(set(mapped)))
        for i, slot in zip(ids, mapped, strict=True):
            for j, buf in enumerate(self.a):
                self.assertEqual(buf[slot, :2].tolist(), [i, j])
                self.assertEqual(buf[slot, -2:].tolist(), [j, i])

    def test_adversarial_predictions(self):
        s = Slots(8)
        rng = np.random.default_rng(310)
        for t in range(128):
            ids = rng.integers(0, 24, 8).tolist()
            guess = [*ids[: t % 5], *rng.integers(0, 32, 8).tolist()][:8]
            exp = [v for v in dict.fromkeys(guess) if v not in s.lru][:2]
            self.r.predict(guess)
            _, loads, u = s.route(ids)
            got = self.r.execute(ids).tolist()
            self.check_bytes(ids, got)
            req, miss, _, issued, used, ready, _ = self.r.stat
            self.assertEqual(
                [req, miss, issued, used],
                [u, len(loads), len(exp), len(set(ids) & set(exp))],
            )
            self.assertLessEqual(ready, used)

    def test_no_pollution(self):
        ids = list(range(8))
        first = self.r.execute(ids)
        self.r.predict([10, 10, 11])
        with self.assertRaises(OSError):
            self.r.predict([8])
        lib.drain(self.r.ctx)
        self.check_bytes(ids, first)
        self.assertEqual(self.r.execute(ids).tolist(), first.tolist())
        self.assertEqual(list(self.r.stat)[3:6], [2, 0, 0])
        self.r.predict([10, 11])
        lib.drain(self.r.ctx)
        ids = [11, 10, 0, 1, 2, 3, 4, 5]
        self.check_bytes(ids, self.r.execute(ids))
        self.assertEqual(list(self.r.stat)[3:6], [2, 2, 2])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Route(self.a, 1, 7, self.fd)
        for ids in [[], [256], list(range(9)), [1] * 65]:
            with self.assertRaises(OSError):
                self.r.execute(ids)
            with self.assertRaises(OSError):
                self.r.predict(ids)

    def test_poison_after_short_read(self):
        os.ftruncate(self.fd, 0)
        self.r.predict([10])
        with self.assertRaises(OSError):
            self.r.execute([10])
        with self.assertRaises(OSError):
            self.r.execute([0])
        with self.assertRaises(OSError):
            self.r.predict([2])

    def test_short_demand(self):
        os.ftruncate(self.fd, 100)
        with self.assertRaises(OSError):
            self.r.execute([0])
        with self.assertRaises(OSError):
            self.r.predict([0])

    def test_shutdown_outstanding(self):
        self.r.predict([13, 16])
        self.r.free()
        self.assertFalse(self.r.free.alive)


class Learning(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryFile()
        self.addCleanup(f.close)
        self.fd = f.fileno()
        f.truncate(256 * STRIDE)
        self.logits = -np.arange(256, dtype=np.float32) * 0.1
        self.ids = [1, 4, 6, 7, 9, 11, 13, 14]

    def new(self):
        r = Route([np.empty((10, n), np.uint8) for n in SIZES], 0, 8, self.fd)
        self.addCleanup(r.free)
        return r

    def test_causal_first_feedback(self):
        a, b = self.new(), self.new()
        for r, learn in [(a, True), (b, False)]:
            r.advise(self.logits, 3, learn)
            self.assertTrue(np.all(r.inspect()[1] == 0))
            with self.assertRaises(OSError):
                r.advise(self.logits, 3, learn)
            r.execute(self.ids)
            self.assertEqual(list(r.stat)[3:5], [2, 1])
            stats, _ = r.inspect()
            self.assertEqual(stats[0], 1)
            self.assertEqual(stats[1], 12)
            self.assertEqual(stats[2], stats[3])
        weights = a.inspect()[1]
        self.assertGreater(weights[5 + 4], 0)  # unissued, actually requested
        self.assertLess(weights[5], 0)
        self.assertTrue(np.all(b.inspect()[1] == 0))
        self.assertTrue(np.all(self.new().inspect()[1] == 0))

    def test_repeat_and_reversal(self):
        r = self.new()

        def train(target):
            for i in range(16):
                r.advise(self.logits, 2, True)
                r.execute(target)
                r.execute(list(range(40, 48)))  # evict all, no new feedback
            return r.inspect()

        stats, w = train(self.ids)
        self.assertGreater(stats[8], 0)
        self.assertLess(stats[2], stats[3])
        stats, w2 = train([0, 2, 3, 5, 8, 10, 12, 16])
        self.assertEqual(stats[0], 32)
        self.assertGreater(w2[5], w[5])
        self.assertLess(w2[6], w[6])
        self.assertLessEqual(abs(w2).max(), 3)

    def test_reject_bad_scores(self):
        r = self.new()
        for logits, w in [
            (np.zeros(255), 4),
            (np.full(256, np.nan), 3),
            (self.logits, 9),
            (self.logits, -1),
        ]:
            with self.assertRaises(OSError):
                r.advise(logits, w, True)
        self.assertFalse(r.inspect()[0].any())

    def test_bad_io_does_not_train(self):
        r = self.new()
        os.ftruncate(self.fd, 0)
        r.advise(self.logits, 5, True)
        with self.assertRaises(OSError):
            r.execute(self.ids)
        self.assertTrue(np.all(r.inspect()[1] == 0))

    def test_cache_mask_and_ties(self):
        r = self.new()
        r.execute([0, 1, 2])
        r.advise(np.zeros(256), 4, False)
        r.execute([0, 1, 2, 3])
        self.assertEqual(list(r.stat)[3:5], [1, 1])
        self.assertEqual(r.inspect()[0][1], 9)
