from pathlib import Path
import unittest, json
import numpy as np
from io292 import read, sha
from network import parse, gradient, softmax, rollout, predict
from worlds import teaching, build, TYPES, UNSEEN, SEEN, probes, sentence
from extension import NEW, additional
from baseline import locate
from study import encode, train, score, protocol, grade, matrices
from active import learn, evaluate, combine
from identify import read_maps
from controls import controls
from sweep import sweep

A = Path("archive")
F = Path("formal")
R = Path("additional")


class Tests(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(4, 4, 2, 3))
        y = np.eye(6)[rng.integers(6, size=(4, 2))]
        d = rng.normal(size=z.shape)
        loss, g = gradient(softmax(z), y)
        small = 1e-6
        numeric = (
            gradient(softmax(z + small * d), y)[0]
            - gradient(softmax(z - small * d), y)[0]
        ) / (2 * small)
        self.assertAlmostEqual(float((g * d).sum()), numeric, places=7)

    def test_materials(self):
        train = {parse(t)[0] for w, y in teaching() for t in w["events"]}
        old = set()
        for g in TYPES + NEW:
            b, k = build(g) if g in TYPES else additional(g)
            self.assertEqual(len(b), 24)
            test = {parse(t)[0] for w in b for t in w["events"]}
            if g in ("wording", "joint", "new_pair", "new_long"):
                self.assertTrue(test.isdisjoint(train))
            else:
                self.assertTrue(test <= train)
            if g in ("pair", "new_pair"):
                self.assertEqual(set(e["ops"] for e in k), set(UNSEEN))
                self.assertFalse(set(UNSEEN) & set(SEEN))
            stories = {sentence(w) for w in b}
            self.assertEqual(len(stories), 24)
            self.assertTrue(stories.isdisjoint(old))
            old.update(stories)
            for i, w in enumerate(b):
                other = b[i ^ 1]
                self.assertNotEqual(w["ctx"], other["ctx"])
                self.assertEqual(w["ctx"][0], other["ctx"][0])
                self.assertEqual(w["item"], other["item"])
                self.assertEqual(sum(v["ctx"] == w["ctx"] for v in b), 2)
                if len(w["events"]) == 4:
                    self.assertEqual(w["start"], other["start"])
                    self.assertEqual(sorted(w["events"]), sorted(other["events"]))
                    self.assertEqual(w["events"][-1], other["events"][-1])
                    self.assertNotEqual(k[i]["goal"], k[i ^ 1]["goal"])
            for i, t, q in probes(b, k):
                j = locate(b, q)
                if t in ("partial", "external"):
                    self.assertIsNone(j)
                    continue
                self.assertEqual(i ^ 1 if t == "swapped" else i, j)
                self.assertEqual(t == "true", q["people"] == k[j]["goal"])

    def test_matched(self):
        for ga, gb, fn in [
            ("familiar", "wording", build),
            ("order", "joint", build),
            ("long_seen", "new_long", additional),
        ]:
            a, ka = fn(ga)
            b, kb = fn(gb)
            self.assertEqual(ka, kb)
            for x, y in zip(a, b, strict=True):
                self.assertEqual(x["start"], y["start"])
                self.assertEqual(x["ctx"], y["ctx"])
                self.assertEqual(
                    [parse(t)[1] for t in x["events"]],
                    [parse(t)[1] for t in y["events"]],
                )

    def test_training(self):
        d = teaching()
        enc = encode(A, d)
        fitted, stats = train(d, enc)
        with np.load(F / "weights.npz") as z:
            for name, w in fitted.items():
                np.testing.assert_allclose(w, z[name], rtol=1e-6, atol=1e-8)
        self.assertEqual(stats, read(F / "learning.json"))
        self.assertEqual(
            matrices(enc["main"], fitted["main"]), read(F / "operators.json")
        )
        study, w, w2, f = learn(F, A)
        np.testing.assert_allclose(w2, np.load(R / "active.npy"))
        self.assertEqual(json.loads(json.dumps(study)), read(R / "discovery.json"))
        for w, y in d + study["feedback"]:
            self.assertEqual(predict(w, f, w2)[-1]["estimate"], y)

    def test_equivariance(self):
        f = combine(A, R)
        w = np.load(R / "active.npy")
        a = dict(
            start=["小刘", "小白"],
            events=["小郭取得产权，保管人未变。", "东西转交给小刘保管，产权不变。"],
        )
        tr = str.maketrans("刘白郭", "胡吴秦")
        b = json.loads(json.dumps(a, ensure_ascii=False).translate(tr))
        z = predict(a, f, w)
        self.assertEqual(z[-1]["estimate"], ["小郭", "小刘"])
        self.assertEqual(
            json.loads(json.dumps(z, ensure_ascii=False).translate(tr)),
            predict(b, f, w),
        )

    def test_seals(self):
        self.assertEqual(protocol(A), read(F / "seal.json"))
        for base in (F, R):
            for f, h in read(base / "manifest.json").items():
                self.assertEqual(sha(base / f), h)
        for f, h in read("../v0291/last/seal.json").items():
            self.assertEqual(sha(Path("../v0291") / f), h)

    def test_replay(self):
        with np.load(F / "weights.npz") as z:
            scores, rows = score(A, encode(A, teaching()), dict(z))
        self.assertEqual(scores, read(F / "summary.json"))
        self.assertEqual(rows, read(F / "details.json"))
        extra, more, route = evaluate(R, F, A)
        self.assertEqual(extra, read(R / "summary.json"))
        self.assertEqual(more, read(R / "details.json"))
        self.assertEqual(route, read(R / "route.json"))
        for g in TYPES:
            for x, y in zip(rows[g]["rows"], more[g]["rows"], strict=True):
                self.assertEqual(x["out"]["main"], y["out"]["before"])

    def test_threshold(self):
        b, k = build("order")

        def passed(h, n):
            return grade(
                [
                    dict(
                        i=i,
                        kind=t,
                        out=dict(
                            x=i
                            if (i < h if t == "true" else i < n and t == "swapped")
                            else None
                        ),
                    )
                    for i, t, q in probes(b, k)
                ],
                "x",
            )["passed"]

        self.assertTrue(passed(20, 1))
        self.assertFalse(passed(19, 0))
        self.assertFalse(passed(24, 2))

    def test_identifiable(self):
        r = controls(R, A)
        self.assertEqual(json.loads(json.dumps(r)), read("controls.json"))
        self.assertEqual((len(r["before"]), len(r["after"])), (8, 1))
        d = read(R / "discovery.json")
        self.assertEqual(json.loads(json.dumps(r["after"][0])), d["after"])
        self.assertIn(d["before"], read("controls.json")["before"])

    def test_exhaustive(self):
        result = sweep(R, F, A)
        self.assertEqual(result, read("sweep.json"))
        self.assertEqual(result["total"], result["operation_sequences"] * 81)
        self.assertEqual(result["known"]["active"]["all_forms_correct"], 479)


if __name__ == "__main__":
    unittest.main()
