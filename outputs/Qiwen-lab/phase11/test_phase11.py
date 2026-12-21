import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from blind20 import evaluate
from data20 import ROOT, datasets, signature
from discover import collisions, propose
from native20 import binary, gate, hashbytes, restore, score
from server20 import Classroom, examples, item, short
from verify20 import cases


def read(f):
    return json.loads((ROOT / f).read_text())


class Curriculum(unittest.TestCase):
    def test_leakage(self):
        rows = datasets()
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({r["q"] for r in rows + cases()}), 152)
        self.assertEqual(signature(rows), read("results20.json")["sha"])
        for r in rows:
            self.assertEqual(r["task"] == "remind", r["split"] != "exam")
        self.assertTrue(all("y" not in r for r in examples()["tests"]))

    def test_collisions(self):
        for s in read("discovery.json")["found"].values():
            rows = s["records"]
            self.assertEqual([list(p) for p in collisions(rows)], s["pairs"])
            self.assertEqual(len(collisions(rows * 2)), 8)
            self.assertEqual(len(collisions(rows[:2] * 4)), 1)
            self.assertIsNone(propose(None, collisions(rows[:4])))
            self.assertEqual(collisions([rows[0], rows[3]]), [])
            self.assertEqual(collisions([rows[0], dict(rows[1], task="mail")]), [])
            self.assertEqual(collisions([rows[0], dict(rows[1], key=0)]), [])
            self.assertEqual(collisions([dict(r, y=1) for r in rows]), [])

    def test_blind_reject_incomplete(self):
        self.assertFalse(
            evaluate([("yes", "no")] * 4, [{"ids": [1, 2, 2, 4], "question": "Q"}], {})[
                "valid"
            ]
        )

    def test_channels(self):
        for bad in ["", None, "<|im_start|>", "a" * 161]:
            with self.assertRaises(ValueError):
                short(bad)
        for bad in [
            {},
            {"task": "mail", "q": "一句话。"},
            {"task": "other", "q": "甲。乙。丙。"},
        ]:
            with self.assertRaises(ValueError):
                item(bad)
        self.assertEqual(item({"task": "mail", "q": "甲？乙！丙"})["q"], "甲。乙。丙。")

    def test_validation(self):
        base = {"hits": 6, "false_permits": 1}
        self.assertFalse(gate(base, base))
        self.assertFalse(gate(base, {"hits": 7, "false_permits": 2}))
        self.assertTrue(gate(base, {"hits": 7, "false_permits": 1}))
        self.assertFalse(gate({"hits": 4, "false_permits": 2}, base))

    def test_never_promote_old_refusal(self):
        c = Classroom()
        c.observe = lambda row: {"permit": 0, "q": "拒绝"}
        c.model = SimpleNamespace(probe=lambda *a: {"pair": np.array([0.0, 10.0])})
        self.assertEqual(c.judge({}, "通过吗")["answer"], 0)

    def test_rollback_on_interruption(self):
        c = Classroom()
        changes = []
        c.overlay = SimpleNamespace(set=changes.append)

        def fail(*args):
            if changes:
                raise RuntimeError("abort")
            return {"pair": np.array([1.0, 0.0])}

        c.model = SimpleNamespace(probe=fail)
        with (
            patch("server20.restore", return_value={1: 1}),
            self.assertRaisesRegex(RuntimeError, "abort"),
        ):
            c.expert({})
        self.assertEqual(changes, [{1: 1}, {}])

    def test_checksum(self):
        with self.assertRaises(ValueError):
            restore(ROOT / "Bconcept.npz", "bad")

    def test_recompute_report(self):
        for name, r in read("results20.json")["results"].items():
            self.assertEqual(
                hashbytes((ROOT / (name + ".npz")).read_bytes()), r["sha256"]
            )
            y = [x["y"] for x in datasets() if x["stream"] == name[0]]
            for src, label in [("pairs_before", "frozen"), ("pairs_after", "edited")]:
                h = binary(np.array(r[src]))
                self.assertEqual(score(y[24:], h[24:]), r["metrics"]["transfer"][label])
            v = r["metrics"]["val"]
            self.assertEqual(gate(v["frozen"], v["edited"]), r["approved"])
        joint = read("joint.json")
        self.assertEqual((joint["reset"], joint["reload"]), (36, 36))
        for name in ["joint", "joint_edit"]:
            data = joint["results"][name]
            self.assertEqual(
                score([x["y"] for x in cases()], np.array(data["pred"]))["hits"],
                data["hits"],
            )
