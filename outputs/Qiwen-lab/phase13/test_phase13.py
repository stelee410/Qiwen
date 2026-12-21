import tempfile
import unittest
from pathlib import Path

import numpy as np

from capture22 import read
from dataset22 import ROOT, digest
from display22 import get, summary
from plastic22 import ZERO, eligible, fit, lost, metrics, restore, sha


class Continual(unittest.TestCase):
    def test_budget(self):
        d = read()
        self.assertEqual(
            {k: len(r) for k, r in d.items()},
            {
                "train": 200,
                "dev": 32,
                "guard_dev": 32,
                "transfer": 64,
                "guard": 48,
                "final": 32,
            },
        )
        s = [(r["question"], r["q"]) for split in d.values() for r in split]
        self.assertEqual(len(s), len(set(s)))
        self.assertEqual(len({r["q"] for rows in d.values() for r in rows}), len(s))
        for rows in d.values():
            for x, y in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(x["question"], y["question"])
                self.assertEqual(x["y"] + y["y"], 1)
        self.assertEqual(ZERO.nbytes, 524288)

    def test_protocol(self):
        self.assertFalse(eligible(27, 27, 0))
        self.assertFalse(eligible(28, 27, 3))
        self.assertTrue(eligible(28, 27, 2))
        self.assertEqual(get("plan")["dataset"], digest(read()))
        self.assertEqual(get("report"), summary())

    def test_timeline(self):
        r = get("live")
        self.assertEqual(len(r["rounds"]), 100)
        self.assertEqual(len({x["hash"] for x in r["rounds"]}), 100)
        d = read()
        for i, p in enumerate(r["curve"]):
            self.assertEqual(p["round"], i * 10)
            self.assertEqual(
                p["hash"], r["rounds"][10 * i - 1]["hash"] if i else sha(ZERO)
            )
            for k in ["dev", "guard_dev", "guard", "transfer"]:
                self.assertEqual(metrics(d[k], p[k]["scores"]), p[k])
            self.assertEqual(
                p["loss"], lost(d["guard"], r["curve"][0]["guard"], p["guard"])
            )
        for k in ["transfer", "guard"]:
            for arm, t in [("A", 0), ("B", 10), ("C", r["selected"] // 10)]:
                self.assertEqual(r["endpoints"][arm][k], r["curve"][t][k])

    def test_checkpoint(self):
        meta = get("manifest")
        f = ROOT / "consolidated.npz"
        a = restore(f, meta["checksum"], meta["dataset"], meta["selected"])
        self.assertEqual(sha(a), get("live")["curve"][meta["selected"] // 10]["hash"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "broken.npz"
            path.write_bytes(f.read_bytes()[:-3])
            with self.assertRaises(ValueError):
                restore(path, meta["checksum"], meta["dataset"], meta["selected"])
        with self.assertRaises(ValueError):
            restore(f, meta["checksum"], meta["dataset"], 0)

    def test_controls(self):
        ref = get("live")
        runs = get("controls")["runs"]
        for k in ("22", "23", "24"):
            self.assertEqual(sorted(runs[k]["order"]), list(range(100)))
            for split in ("transfer", "guard"):
                self.assertEqual(
                    runs[k]["curve"][-1][split], ref["endpoints"]["B"][split]
                )
        for name in ("frozen", "reverse", "random"):
            self.assertEqual(runs[name]["selected"], 0)

    def test_sparse_solver(self):
        # Against a direct small dense reference, independent of stored model traces.
        rng = np.random.default_rng(5)
        n = 4
        z = {
            "x": rng.normal(size=(n, 2, 512)),
            "ids": np.tile([[3, 1], [1, 2]], (2, 1)),
            "p": np.ones((n, 2)) / 2,
            "u": rng.normal(size=(n, 12)),
            "direction": rng.normal(size=12),
        }
        y = np.array([1, 0, 1, 0])
        f = fit(z, np.arange(n), y)
        w = np.zeros((n, 4, 512))
        for i in range(n):
            w[i, z["ids"][i]] = z["x"][i] / 2
        w = w.reshape(n, -1)
        d = z["direction"]
        t = (
            (2 * y - 1) * 5 * np.sqrt((z["u"] ** 2).mean(axis=1) + 1e-6) - z["u"] @ d
        ) / np.linalg.norm(d)
        gram = w @ w.T
        dense = w.T @ np.linalg.solve(
            gram + 0.03 * gram.diagonal().mean() * np.eye(n), t
        )
        np.testing.assert_allclose(f[:4].ravel(), dense, atol=1e-7)
        self.assertFalse(f[4:].any())

    def test_generation(self):
        r = get("sensitivity")
        self.assertEqual(r["checksum"], get("manifest")["checksum"])
        self.assertEqual(len(r["trials"]), 2)
        for z in r["trials"]:
            for k in ["A", "C"]:
                self.assertEqual(z[k], metrics(read()["transfer"], z[k]["scores"]))
