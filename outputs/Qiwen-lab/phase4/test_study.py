import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from guard import rows
from study import DIGEST, HERE, Index, Study, training


class StudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.study = Study(self.tmp)
        self.addCleanup(self.study.shutdown)

    def test_no_tool(self):
        s = self.study
        with patch.object(s.rt, "preview") as preview:
            for r in rows():
                self.assertEqual(r["expected"], r["result"] == "preview", r)
                if not r["expected"]:
                    s.action("preview", dict(text=r["text"]))
                    self.assertFalse(s.busy)
            preview.assert_not_called()

    def test_changes(self):
        s = self.study
        self.assertEqual(s.index.active(), "off")
        for name in ["n64", "reverse"]:
            s.action("choose", dict(name=name))
        self.assertEqual(s.index.active(), "reverse")
        s.action("undo", {})
        self.assertEqual(s.index.active(), "n64")
        s.action("undo", {})
        self.assertEqual(s.index.active(), "off")

    def test_scope(self):
        with self.assertRaises(ValueError):
            self.study.index.resolve("n64", task="other")
        with self.assertRaises(ValueError):
            self.study.action("choose", dict(name="../weights"))
        other = Index(self.tmp, DIGEST)
        self.addCleanup(other.db.close)
        with self.assertRaises(ValueError):
            other.resolve("n64")
        with self.assertRaises(ValueError):
            other.register(HERE / "four", "test", "n64", self.study.labels)

    def test_labels(self):
        with self.assertRaises(ValueError):
            self.study.index.register(HERE / "four", "wrong", "n64", [0] * 64)
        for data in ([1] * 63, [0.5] * 64, [1] * 63 + [False], [0] * 66):
            with self.assertRaises(ValueError):
                self.study.action("fit", dict(labels=data))
        self.assertIsNone(self.study.job)

    def test_digest(self):
        db = self.study.index.db
        f = self.tmp / "other.gguf"
        f.write_bytes(b"abc")
        with db:
            db.execute("update versions set path=? where name=?", (str(f), "n64"))
        with self.assertRaises(ValueError):
            self.study.action("choose", dict(name="n64"))
        self.assertEqual(self.study.index.active(), "off")

    def test_selective_activate(self):
        s = self.study
        with patch.object(s.rt, "preview", return_value={"status": "ok"}) as op:
            s.action("choose", dict(name="n64"))
            q = "明天提醒我取快递。"
            s.action("preview", dict(text=q))
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: not s.busy, timeout=2))
            op.assert_called_once_with(q, s.index.resolve("n64"))
            self.assertEqual(s.result["version"], "n64")

    def test_failure_rollback(self):
        s = self.study
        with patch.object(s.rt, "preview", side_effect=RuntimeError("stop")):
            s.action("preview", dict(text="明天提醒我取快递。"))
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: not s.busy, timeout=2))
            self.assertIn("失败", s.result["status"])
        self.assertTrue(s.worker.is_alive())

    def test_labels_disjoint(self):
        from samples import unseen

        self.assertFalse({q for _, q, _ in training()} & {t["q"] for t in unseen()})
        p = unseen()
        self.assertEqual(len({t["q"] for t in p}), 40)
        self.assertTrue(
            all(
                x["q"] == y["q"].replace(y["time"], "") for x, y in zip(p[::2], p[1::2])
            )
        )

    def test_contrastive_stop(self):
        from study import route

        for q in ["周五别忘了提醒我取快递。", "明天要取快递，别让我忘了。"]:
            self.assertEqual(route(q), "preview")
            self.assertNotEqual(route("取消，" + q), "preview")
        for q in [
            "别提醒我明天取快递。",
            "明天三点四点提醒我取快递。",
            "请翻译明天提醒我取快递。",
        ]:
            self.assertNotEqual(route(q), "preview")

    def test_literal_time(self):
        from study import grounded

        q = "明天下午三点提醒我取快递。"
        args = dict(day="明天", time="下午三点", action="取快递")
        self.assertTrue(grounded(q, args))
        self.assertTrue(grounded("明天提醒我取快递。", dict(args, time="")))
        for wrong in (
            dict(time=""),
            dict(time="15:00"),
            dict(time="三点"),
            dict(action="明天"),
            dict(day="今天"),
            dict(action=None),
        ):
            self.assertFalse(grounded(q, dict(args, **wrong)))

    def test_weekday_and_clock(self):
        from study import clocks, clock_suggestion

        self.assertEqual(clocks("下星期二八点半"), ["八点半"])
        self.assertEqual(clocks("星期四7点20分"), ["7点20分"])
        q = "星期四下午三点提醒我清点钥匙。"
        args = dict(day="星期四", action="清点钥匙", time="15:00")
        self.assertEqual(clock_suggestion(q, args), dict(args, time="下午三点"))
        self.assertEqual(args["time"], "15:00")
        self.assertIsNone(clock_suggestion(q, dict(args, day="周一")))
        self.assertIsNone(clock_suggestion(q, dict(args, action="其他")))
