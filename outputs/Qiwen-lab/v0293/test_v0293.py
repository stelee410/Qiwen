import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from io292 import read, sha
from inventory import OLD, NEW, listed, inventory
from simulation import demonstration, packs, history, probes, grade
from baseline import locate
from run293 import setup, inputs, seal, evaluate
from align import codebook, train, signature
from follow import load, EXTRA, choose, fresh_pack, evaluate as verify_extra
from network import parse
from audit293 import audit
from bundle import transform, export
from use import simulate

F = Path("formal")
R = Path("followup")
C = Path("cache")
D = Path("final_cache")


def roundtrip(v):
    return json.loads(json.dumps(v))


class Alignment(unittest.TestCase):
    def test_isolation(self):
        train_set = {r["text"] for r in demonstration()}
        self.assertEqual(len(train_set), 75)
        held = {t for lex in NEW.values() for t in listed(lex)}
        last = {t for lex in EXTRA.values() for t in listed(lex)}
        self.assertEqual((len(held), len(last)), (60, 40))
        self.assertFalse(train_set & held or last & set(inventory()))
        prior = {
            parse(s)[0] for b, k in history().values() for w in b for s in w["events"]
        }
        self.assertFalse(held & prior)
        self.assertEqual(len(train_set & prior), 15)
        self.assertTrue({row["text"] for row in read(R / "feedback.json")} <= held)
        for r in demonstration():
            self.assertEqual(set(r), {"text", "trials"})
            for t in r["trials"]:
                self.assertEqual(set(t), {"people", "events", "final"})
                self.assertEqual(len(set(t["people"])), 4)
                self.assertEqual(r["text"], parse(t["events"][0])[0])

    def test_renaming(self):
        for row in demonstration():
            new = json.loads(json.dumps(row, ensure_ascii=False).replace("老", "新"))
            self.assertEqual(signature(row), signature(new))
        self.assertEqual(len(set(map(signature, demonstration()))), 5)
        self.assertEqual(len(set(signature(r, True) for r in demonstration())), 2)

    def test_training_only(self):
        z = inputs(C)
        _, a, _ = setup(z)
        rows = demonstration()
        full, _ = train(z, rows, a, "main")
        pos = [i for i, t in enumerate(z["texts"]) if t in {r["text"] for r in rows}]
        smaller, _ = train({k: v[pos] for k, v in z.items()}, rows, a, "main")
        with np.load(F / "main.npz") as m:
            for k in full:
                np.testing.assert_allclose(full[k], smaller[k], atol=1e-12)
                np.testing.assert_allclose(full[k], m[k], atol=1e-12)
        with np.load(R / "active.npz") as m:
            np.testing.assert_array_equal(m["proto"], full["proto"])

    def test_matched(self):
        all_packs = {
            **packs(),
            **{
                g + str(n): fresh_pack(n, lex)
                for g, lex in EXTRA.items()
                for n in (2, 4)
            },
        }
        for g, (b, k) in all_packs.items():
            self.assertEqual(len(b), 24)
            for i, w in enumerate(b):
                self.assertEqual(sum(w["ctx"] == z["ctx"] for z in b), 2)
                self.assertNotEqual(k[i]["goal"], k[i ^ 1]["goal"])
                if len(w["events"]) == 4:
                    partner = b[i ^ 1]
                    self.assertEqual(sorted(w["events"]), sorted(partner["events"]))
                    self.assertEqual(w["events"][-1], partner["events"][-1])
            for i, t, q in probes(b, k):
                j = locate(b, q)
                if t in ("partial", "external"):
                    self.assertIsNone(j)
                else:
                    self.assertEqual(j, i ^ 1 if t == "swapped" else i)
                    self.assertEqual(k[j]["goal"] == q["people"], t == "true")
        for group in (NEW, EXTRA):
            for n in [2, 4]:
                texts = []
                for g in group:
                    b, k = all_packs[g + str(n)]
                    texts.append(
                        (
                            k,
                            [
                                (
                                    r["item"],
                                    r["start"],
                                    r["ctx"],
                                    [parse(s)[1] for s in r["events"]],
                                )
                                for r in b
                            ],
                        )
                    )
                self.assertTrue(all(x == texts[0] for x in texts))

    def test_bars(self):
        def passed(h, n, kind):
            b, k = packs()["daily2"]
            rows = [
                dict(
                    i=i,
                    kind=t,
                    out=dict(
                        x=i if (i < h if t == "true" else i < n and t == kind) else None
                    ),
                )
                for i, t, q in probes(b, k)
            ]
            return grade(rows, "x")["passed"]

        for t in ("swapped", "one_wrong", "reverse"):
            self.assertTrue(passed(20, 1, t))
            self.assertFalse(passed(19, 0, t))
            self.assertFalse(passed(24, 2, t))
        for t in ("external", "partial"):
            self.assertFalse(passed(24, 1, t))

    def test_seals(self):
        self.assertEqual(read(F / "seal.json"), seal(C))
        for d in [F, R]:
            for name, h in read(d / "manifest.json").items():
                self.assertEqual(sha(d / name), h)
        self.assertEqual(
            sha(OLD / "additional/active.npy"),
            read(OLD / "additional/manifest.json")["active.npy"],
        )

    def test_replay(self):
        d = evaluate(F, C, False)
        for name, value in d.items():
            self.assertEqual(roundtrip(value), read(F / (name + ".json")))
        for name, record in read(OLD / "additional/details.json").items():
            for old, new in zip(record["rows"], d["cases"][name]["rows"], strict=True):
                self.assertEqual(old["query"], new["query"])
                self.assertEqual(old["out"]["active"], new["out"]["legacy"])

    def test_budget(self):
        d = verify_extra(R, F, C, D, False)
        for name, value in d.items():
            self.assertEqual(roundtrip(value), read(R / (name + ".json")))
        for k, record in read(F / "cases.json").items():
            for a, b in zip(record["rows"], d["cases"][k]["rows"], strict=True):
                self.assertEqual(a["out"]["main"], b["out"]["before"])
        self.assertEqual(len(d["feedback"]), 4)
        self.assertTrue(all(len(t["samples"]) == 4 for t in d["random"]))
        self.assertEqual(choose({"a": [0, 2], "b": [1, 1.1]}, 1), ["b"])

    def test_export(self):
        with TemporaryDirectory() as td:
            file = Path(td) / "m.npz"
            export(file, F, R, C)
            with np.load(file) as m, np.load("semantic.npz") as saved:
                self.assertEqual(
                    set(saved.files),
                    {"codes", "proto", "w", "center", "mean", "spread", "rule"},
                )
                for k in saved.files:
                    np.testing.assert_array_equal(m[k], saved[k])
                np.testing.assert_array_equal(
                    saved["rule"], np.load(OLD / "additional/active.npy")
                )
                z = load(C, D)
                x = transform(z, m)
                expected = read(R / "labels.json")
                self.assertEqual(len(expected), 205)
                for t, s in zip(z["texts"], x @ m["w"], strict=True):
                    np.testing.assert_allclose(s, expected[t]["afterScores"], atol=1e-6)
                b = read(R / "cases.json")
                for g, d in b.items():
                    for i, w in enumerate(d["bank"]):
                        res = simulate(
                            dict(
                                start=w["start"],
                                steps=[
                                    (parse(s)[1], parse(s)[0].replace("小林", "{人}"))
                                    for s in w["events"]
                                ],
                            ),
                            dict(zip(z["texts"], x, strict=True)),
                            m,
                        )
                        self.assertEqual(
                            [[r["物主"], r["保管人"]] for r in res],
                            [row["estimate"] for row in d["trace"][i]["active"]],
                        )

    def test_counterfactual(self):
        from counter import audit_changes, change, OPS
        from simulation import groups

        r = audit_changes()
        self.assertEqual(r, read("counter.json"))
        self.assertEqual(len({row["effects"] for row in r["worlds"]}), 44)
        for row in r["worlds"]:
            self.assertTrue(
                all(a != b for a, b in zip(OPS, row["effects"], strict=True))
            )
            self.assertEqual(sum(row["formal"].values()), 60)
            self.assertEqual(sum(row["final"].values()), 40)
        pair = zip(demonstration(), change(dict(zip(OPS, "BCDEA"))), strict=True)
        for a, b in pair:
            self.assertEqual(a["text"], b["text"])
            self.assertEqual(
                signature(a) == signature(b), a["text"] in groups()["anchors"]
            )
            for x, y in zip(a["trials"], b["trials"], strict=True):
                for name in ["people", "events"]:
                    self.assertEqual(x[name], y[name])

    def test_sweep(self):
        a = audit()
        self.assertEqual(a, read("audit.json"))
        self.assertEqual(a["cross"]["formal"]["before"]["hit"], 58)
        self.assertEqual(a["cross"]["final"]["active"]["used"], 5)
        self.assertEqual(a["cross"]["formal"]["before"]["same"]["total"], 330)
        self.assertEqual(a["cross"]["formal"]["before"]["different"]["total"], 1440)
        self.assertTrue(
            all(x["active"]["all_forms"] == 479 for x in a["sweep"].values())
        )


if __name__ == "__main__":
    unittest.main()
