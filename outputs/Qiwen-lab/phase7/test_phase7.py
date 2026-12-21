import unittest

import numpy as np

from learn7 import blank, curriculum, load, update
from lesson import dataset
from report7 import load_report
from resume7 import restore


class TestSchool(unittest.TestCase):
    def test_separation(self):
        d = dataset()
        self.assertTrue({r["q"] for r in d[:128]}.isdisjoint(r["q"] for r in d[128:]))
        for seed in range(130, 135):
            plan = curriculum(seed)
            self.assertEqual(sorted(np.concatenate(plan)), list(range(256)))
            for batch in plan:
                self.assertTrue((batch[::2] + 1 == batch[1::2]).all())

    def test_guard(self):
        f = load(True)
        self.assertEqual(len(f["x"]), 256)
        with self.assertRaises(AssertionError):
            update(f, blank(f), np.array([256]))

    def test_unseen_expert(self):
        report = load_report("school")
        a = restore(report, "replay", 8)[0]
        self.assertTrue((np.asarray(a)[:, 0] == 0).all())
        report["revision"] = "other"
        with self.assertRaises(ValueError):
            restore(report, "replay", 8)

    def test_reproducible(self):
        report = load_report("school")
        self.assertEqual(report["rollback"], 160)
        for name in ("replay", "correct"):
            rows = report["feedback"]["130-" + name]
            self.assertTrue(
                all(
                    set(lesson) <= set(batch[::2] // 2)
                    for lesson, batch in zip(rows, curriculum(130), strict=True)
                )
            )
        for part in ("matched", "paged"):
            self.assertEqual(load_report(part)["rollback"], 160)
        self.assertEqual(load_report("resume")["checked"], 320)
