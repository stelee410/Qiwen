import re
import unittest
from collections import Counter

import numpy as np

from analyze import extra, first, read
from facts import KEYS, answer
from fresh import negatives
from plastic import predict, validate
from run import HERE, digest, packet

root = HERE / "first"


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(root / "episodes.json")
        cls.s = first(root)
        cls.extra = extra()

    def test_no_gold_inputs(self):
        for m in "AC":
            self.assertEqual(
                packet(m, self.data), {"mode": m, "queries": self.data["queries"]}
            )
        self.assertNotIn("facts", packet("train", self.data))
        for m in "BD":
            self.assertEqual(set(packet(m, self.data)), {"facts", "mode", "queries"})
        self.assertFalse(
            any(
                re.search(r"[0-9]{8}", q)
                for q in self.data["train"] + self.data["queries"]
            )
        )

    def test_scoring(self):
        self.assertEqual(
            self.s["results"]["C"]["per_history"], [22, 24, 22, 19, 21, 21]
        )
        self.assertTrue(self.s["primary"])
        self.assertFalse(self.s["transfer_and_retention"])
        self.assertEqual(self.s["results"]["D"]["clue"]["error"], 10)
        self.assertEqual(self.s["results"]["swap"]["rewrite"]["correct"], 40)
        self.assertEqual(self.s["results"]["C"]["lost"], 59)

    def test_isolation(self):
        saved = read(HERE / "isolated.json")
        self.assertEqual(saved["inputs"], ["brain.npz"])
        self.assertEqual(saved["weight"], digest(root / "weights/0.npz"))
        self.assertTrue(set(saved["queries"]).isdisjoint(self.data["train"]))
        self.assertTrue(set(saved["queries"]).isdisjoint(self.data["queries"]))
        self.assertTrue(set(saved["queries"]).isdisjoint(negatives()))
        self.assertEqual(saved["matches"], {"action": 48, "key": 48})
        lookup = dict(
            zip(
                [q for _, q, _ in read(HERE / "followup/probes.json")],
                read(HERE / "followup/probe.json")["arms"][0]["plain"],
                strict=True,
            )
        )
        for q, x in zip(saved["queries"], saved["answers"], strict=True):
            self.assertIsNone(x["value"])
            self.assertEqual(
                (x["action"], x["key"]), (lookup[q]["action"], lookup[q]["key"])
            )

    def test_extra(self):
        self.assertEqual(self.extra["nearest"]["fresh"]["key"], 144)
        self.assertEqual(self.extra["nearest"]["clue"]["key"], 144)
        self.assertEqual(self.extra["gated"]["foil"]["issued"], 132)
        for k in ("guard", "subtract"):
            self.assertEqual(self.extra["gated"][k]["lost"], 0)
        self.assertEqual(self.extra["gated"]["transfer"]["issued"], 0)

    def test_fact_only(self):
        record = self.data["trials"][0]["facts"]
        z = np.zeros(28, dtype="f")
        for k, f in record.items():
            result = answer(f["text"], np.zeros(4, dtype="f"), z, record)
            self.assertEqual(
                (result["key"], result["action"], result["value"]),
                (k, f["action"], f["value"]),
            )
        z[5] = 7
        self.assertEqual(answer("示例", np.zeros(4), z, None)["key"], KEYS[1])
        self.assertIsNone(answer("示例", np.zeros(4), z, None)["value"])
        z[4] = 6
        self.assertIsNone(answer("示例", np.zeros(4), z, record)["key"])

    def test_actions_and_routes_independent(self):
        for m in "ABCD":
            data = read(root / (m + ".json"))
            for run in data["runs"]:
                self.assertEqual(len(run["pred"]), 112)
                self.assertTrue(all(0 <= p["action"] < 4 for p in run["pred"]))
                if m in "AC":
                    self.assertTrue(all(p["value"] is None for p in run["pred"]))
        self.assertEqual(len(set(read(root / "C.json")["files"].values())), 6)

    def test_params(self):
        with np.load(root / "weights/0.npz", allow_pickle=False) as arr:
            params = dict(arr)
        self.assertEqual(sum(v.size for v in params.values()), 16774812)
        with self.assertRaises(ValueError):
            validate({**params, "prompt": np.ones(10)})
        x = np.ones((2, 7680), dtype=np.float32)
        y = predict(params, x)
        self.assertEqual(y.shape, (2, 28))
        np.testing.assert_array_equal(y[0], y[1])
        params["v"].fill(0)
        params["c"].fill(0)
        np.testing.assert_array_equal(predict(params, x), np.zeros((2, 28)))

    def test_disjoint(self):
        for t in self.data["trials"]:
            self.assertEqual(
                Counter(y["kind"] for y in t["gold"]),
                {"repeat": 24, "rewrite": 24, "clue": 24, "guard": 24, "transfer": 16},
            )
            self.assertEqual(len({f["action"] for f in t["facts"].values()}), 4)
            self.assertTrue(all(len(str(f["value"])) == 8 for f in t["facts"].values()))

    def test_report(self):
        s = read(HERE / "first-results.json")
        self.assertEqual(s, {**self.s, "additional": self.extra})
        page = (HERE / "index.html").read_text()
        self.assertNotIn("/*PAYLOAD*/", page)
        self.assertNotIn("http://", page)
        self.assertEqual(page.count('"source":'), 672)
