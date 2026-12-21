import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from adaptive import allowed, improvement, orient, polarity, report, select, temporary
from channels import compile_steps, execute, teach
from journal import Journal
from samples21 import ROOT, TITLES, exam, lesson, manifest
from server21 import configure


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


class Policy(unittest.TestCase):
    def test_source(self):
        self.assertEqual(manifest(), read("splits"))
        self.assertEqual(manifest(), read("outcomes")["splits"])
        for k in TITLES:
            training, val, audit = lesson(k)
            self.assertEqual(
                [len(x) for x in [training, val, audit, exam(k)]], [16, 8, 8, 12]
            )
            self.assertEqual(
                len({x["q"] for x in training + val + audit + exam(k)}), 44
            )
            for n in [1, 3, 8]:
                self.assertEqual(
                    configure({"key": k, "rows": training[: 2 * n]})[1],
                    training[: 2 * n],
                )
            for rows in [
                training[:2] * 3,
                val[:2],
                audit[:2],
                exam(k)[:2],
                training[:1],
            ]:
                with self.assertRaises(ValueError):
                    configure({"key": k, "rows": rows})

    def test_insufficient(self):
        train, val, audit = lesson("B")
        r, w = select(None, None, train[:2], val, audit)
        self.assertEqual((r["decision"], w), ("wait", {}))
        for n in (3, 8):
            for vote in ("C", "?"):
                for score in (4, 8):
                    self.assertEqual(allowed(vote, n, {"hits": score}), "wait")
        self.assertEqual(allowed("B", 8, {"hits": 7}), "concept")
        self.assertEqual(allowed("A", 3, {"hits": 5}), "wait")
        self.assertEqual(allowed("A", 8, {"hits": 5}), "trial")

    def test_reject_regression(self):
        base = {
            "truth": [1] * 8,
            "pred": [1] * 5 + [0] * 3,
            "hits": 5,
            "false_permits": 0,
        }
        good = dict(base, pred=[1] * 7 + [0], hits=7)
        self.assertTrue(improvement(base, good, 2))
        self.assertFalse(improvement(base, dict(good, pred=[0] + [1] * 7), 2))
        self.assertFalse(improvement(base, dict(good, false_permits=1), 2))

    def test_recompute(self):
        items = read("outcomes")["results"]
        for k, d in items.items():
            t = d["test"]
            rev = d["decision"]["reverse"]
            self.assertEqual(t["concept"], report(exam(k), orient(t["scores"], rev)))
            self.assertEqual(
                t["selected"], report(exam(k), orient(t["after"] or t["scores"], rev))
            )
            self.assertEqual(t["rollback"], 12 if k == "B" else 0)
        self.assertEqual(
            [
                sum(d["test"][key]["hits"] for d in items.values())
                for key in ("before", "concept", "selected")
            ],
            [24, 41, 42],
        )
        self.assertEqual(sum(d["control"]["hits"] for d in items.values()), 42)

    def test_direction(self):
        tr = lesson("C")[0]
        self.assertTrue(polarity(tr, [[1, 0], [0, 1]] * 8))
        self.assertFalse(polarity(tr, [[1, 0]] * 16))

    def test_restore(self):
        changes = []
        mock = SimpleNamespace(current={}, set=changes.append)
        with self.assertRaises(RuntimeError), temporary(mock, {43: 1}):
            raise RuntimeError()
        self.assertEqual(changes, [{43: 1}, {}])

    def test_scores(self):
        b = read("base146")
        for f in ["fast146", "fast128"]:
            x = read(f)
            for run in x["steps"]:
                self.assertEqual(run["scores"], b["steps"][0]["scores"])
            self.assertEqual(x["text"], b["text"])

    def test_reuse(self):
        self.assertEqual(
            [r["entry"] for r in read("route_cold")["rows"]],
            [r["entry"] for r in read("route_reuse")["rows"]],
        )
        self.assertGreater(read("route_reuse")["reused"], 0)


class Learning(unittest.TestCase):
    def test_order(self):
        self.assertEqual(compile_steps("以后处理名单先转小写再去重。"), "LD")
        self.assertEqual(execute("LD", "B,b,A")[-1]["values"], ["b", "a"])
        self.assertEqual(execute("DL", "B,b,A")[-1]["values"], ["b", "b", "a"])
        for text in (
            "不要对名单去重",
            "把名单去重后上传",
            "先去重再升序",
            "整理清单先过滤再去重",
        ):
            self.assertEqual(compile_steps(text), "")

    def test_tool(self):
        with patch("channels.classify", return_value=("T", "1+2")):
            self.assertEqual(teach(None, "计算 1+2")["output"], "3")
            self.assertNotIn("output", teach(None, "计算 31+2"))
        self.assertFalse(teach(None, "密码是123")["save"])

    def test_routes(self):
        rows = read("routing_checked")["rows"]
        self.assertEqual(sum(r["target"] == r["kind"] for r in rows), 24)
        self.assertEqual(
            [r["steps"] for r in rows if r["kind"] == "S"], ["LD", "DZ", "AR", "", ""]
        )

    def test_one_journal(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "book.db"
            j = Journal(p)
            m, k, s, t = read("routing_checked")["demo"]
            j.add(m)
            i = j.add(m)
            j.add(k)
            idx = j.add(s)
            self.assertIsNone(j.add(t))
            record = {"key": "A", "token": "once", "decision": {"decision": "concept"}}
            j.keep(record, {})
            j.close()
            j = Journal(p)
            self.assertEqual(len(j.notes()), 3)
            self.assertEqual(j.recall("这个项目叫什么？")[0]["source"], m["q"])
            self.assertEqual(j.skill(idx), "DA")
            self.assertEqual(j.load("once"), (record["decision"], {}))
            j.keep(dict(record, token="new"), {})
            with self.assertRaises(ValueError):
                j.load("once")
            j.discard("new")
            self.assertFalse(j.latest())
            j.forget(i)
            self.assertFalse(j.recall("这个项目叫什么？"))
            j.forget(idx)
            with self.assertRaises(ValueError):
                j.skill(idx)
            j.close()
