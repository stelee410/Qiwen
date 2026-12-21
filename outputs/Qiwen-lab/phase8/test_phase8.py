import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cases import cases
from live import human
from memory8 import Coach, Ledger, eligible
from weights import HERE, INITIAL, Runtime, decode, encode


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "store"

    def test_guard(self):
        baseline = [True] * 27 + [False] * 5 + [True] * 18 + [False] * 14
        candidate = baseline.copy()
        candidate[-1] = True
        self.assertTrue(eligible(baseline, baseline, candidate))
        self.assertFalse(eligible(baseline, baseline, baseline))
        self.assertFalse(eligible(baseline, baseline, [False] * 32 + [True] * 32))
        candidate[:2] = [False] * 2
        candidate[27:29] = [True] * 2
        self.assertFalse(eligible(baseline, baseline, candidate))

    def test_version_guard(self):
        store = Ledger(self.path)
        self.addCleanup(store.close)
        self.assertTrue(store.add("a", {"x": np.arange(3)}))
        self.assertFalse(store.add("a", {"x": np.arange(3)}))
        with self.assertRaises(ValueError):
            store.add("a", {"x": np.arange(4)})
        with self.assertRaises(RuntimeError):
            store.finish(0, 0, INITIAL, ["a"], {"accepted": True})
        self.assertTrue(store.pending())
        store.finish(0, 1, INITIAL, ["a"], {"accepted": False})
        self.assertFalse(store.pending())
        self.assertEqual(store.current()[0], 0)
        store.db.execute("UPDATE versions SET sha='corrupt'")
        with self.assertRaises(ValueError):
            store.current()

    def test_data(self):
        self.assertEqual(len({r["q"] for r in cases()}), 304)
        self.assertEqual(encode(decode(encode(INITIAL))), encode(INITIAL))


class TestLoop(unittest.TestCase):
    def test_interrupt_restart_and_rollback(self):
        rt = Runtime()
        self.addCleanup(rt.close)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            coach = Coach(rt, path)
            with self.assertRaises(ValueError):
                rt.example(96)
            plan = json.loads((HERE / "trials.json").read_text())["trials"][0]
            for i in plan["ids"][:6]:
                coach.teach(str(i), rt.example(i))
            coach.start()
            self.assertIsNone(coach.tick(busy=True))
            self.assertEqual(coach.tick(), "fit")
            self.assertEqual(coach.tick(), "check")
            self.assertEqual(coach.log.current()[0], 0)
            coach.log.close()
            resumed = Coach(rt, path)
            self.assertTrue(resumed.job)
            while resumed.job:
                event = resumed.tick()
            self.assertEqual(event["accepted"], plan["trace"][0]["accepted"])
            for i in plan["ids"][6:12]:
                resumed.teach(str(i), rt.example(i))
            resumed.start()
            while resumed.job:
                resumed.tick()
            self.assertGreater(resumed.log.current()[0], 0)
            while resumed.undo():
                pass
            self.assertEqual(encode(INITIAL), encode(resumed.log.current()[2]))
            self.assertFalse(resumed.log.examples())
            self.assertIn(
                "测评集", human(rt, resumed, "教 工作 待办 " + rt.rows[96]["q"])
            )
            q = "业务上的安排，周六提醒我取邮票。"
            before = human(rt, resumed, q)
            self.assertIn("临时预览", human(rt, resumed, "教 工作 待办 " + q))
            self.assertEqual(human(rt, resumed, q), before)
            self.assertIsNone(resumed.tick(busy=True))
            self.assertEqual(resumed.tick(), "fit")
            self.assertIn("已记录", human(rt, resumed, "教 工作 待办 " + q))
            self.assertIn("不同反馈", human(rt, resumed, "教 工作 日历 " + q))
            human(rt, resumed, "放弃未巩固")
            self.assertIsNone(resumed.job)
            self.assertFalse(resumed.log.pending())
            self.assertFalse(resumed.log.examples())
            resumed.log.close()
