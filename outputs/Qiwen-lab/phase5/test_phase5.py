import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile, shutil
from hybrid import scope, predict
from native import MemoryGate, check, load
from challenge import traps
from contexts import test as cases, controls, train
from followup5 import items, other
from preview import as_written
from mixture import project, np
from report5 import summary


class Research(unittest.TestCase):
    def test_scope(self):
        with (
            patch("hybrid.server") as call,
            patch("hybrid.subprocess.run") as worker,
            patch.object(MemoryGate, "route") as lookup,
        ):
            self.assertTrue(all(not row["key"] for row in predict(traps())["rows"]))
            call.assert_not_called()
            worker.assert_not_called()
            lookup.assert_not_called()

    def test_unchanged(self):
        for name in ("hybrid", "fresh"):
            for row in load(name)["rows"]:
                self.assertEqual(scope(row["q"]), row["source"] != "scope")

    def test_memory(self):
        m = MemoryGate()
        self.addCleanup(m.close)
        self.assertEqual(m.route("工作安排，明天提醒我取件。"), "A")
        self.assertEqual(m.route("个人安排，明天提醒我取件。"), "B")
        self.assertIsNone(m.route("工作安排和个人安排，明天提醒我取件。"))
        m.db.db.execute("update expert set sha='broken'")
        self.assertIsNone(m.route("工作安排，明天提醒我取件。"))

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            for name in [
                "bank.json",
                "gate.npz",
                "joint.gguf",
                "A.gguf",
                "B.gguf",
                "A.json",
                "B.json",
            ]:
                shutil.copy(name, td)
            check(Path(td))
            shutil.copy("B.gguf", Path(td) / "A.gguf")
            with self.assertRaises(ValueError):
                check(Path(td))

    def test_project(self):
        pairs = [(np.array([[k]]), np.ones((1, 1))) for k in (1, 3)]
        y = project(np.ones((3, 1)), np.full((3, 1), 2.0), pairs, np.array([0, 1, -1]))
        np.testing.assert_array_equal(y[:, 0], [3, 5, 2])
        with self.assertRaises(ValueError):
            project(np.ones((3, 1)), y, pairs, np.array([0, 2, -1]))

    def test_calendar(self):
        args = dict(day="三号", time="08:30", action="取件")
        self.assertEqual(
            as_written("星期二八点半提醒我取件。", args),
            dict(day="星期二", time="八点半", action="取件"),
        )
        self.assertIsNone(as_written("明天或后天提醒我取件。", args))
        self.assertIsNone(as_written("明天提醒我买菜。", args))

    def test_disjoint(self):
        qs = [t["q"] for t in cases() + items()] + controls() + other() + traps()
        self.assertEqual(len(set(qs)), 100)
        self.assertFalse(
            set(qs)
            & ({q for k in "AB" for _, q, _ in train(k)} | set(load("safe")["neutral"]))
        )

    def test_records(self):
        result = summary()
        self.assertEqual(result["effects"], dict(rollback=48, off=48))
        self.assertEqual(result["primary"]["triggered"], 0)
        self.assertEqual(result["additional"]["triggered"], 0)
        self.assertGreater(
            result["arms"]["gated"]["total"], result["arms"]["joint"]["total"]
        )
