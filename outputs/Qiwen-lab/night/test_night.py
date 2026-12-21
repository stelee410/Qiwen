import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from plastic22 import lost, metrics
from plastic22 import sha as ahash

from blind import blind
from common_night import END, TZ, check, get, sha
from compare import indices
from stream import stream


class Night(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(
            datetime.fromtimestamp(END, TZ).isoformat(), "2026-12-14T08:00:00+08:00"
        )
        with patch("time.time", return_value=END), self.assertRaises(SystemExit):
            check()

    def test_data(self):
        plan = get("plan.json")
        for name, rows in [("stream", stream()), ("blind", blind())]:
            self.assertEqual(sha(name + ".json"), plan[name])
            self.assertEqual(rows, get(name + ".json"))
            self.assertEqual(len(rows), 2000 if name == "stream" else 64)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a["y"] + b["y"], 1)
                self.assertEqual(a["question"], b["question"])
        material = [x["q"] for x in stream() + blind()]
        prior = {x["q"] for rows in get("../phase13/items.json").values() for x in rows}
        self.assertEqual(len(set(material)), 2064)
        self.assertFalse(set(material) & prior)

    def test_main(self):
        runs = [get(f"main-31-{j:02}.json") for j in range(11)]
        self.assertEqual(len({r["pid"] for r in runs}), 11)
        self.assertEqual([x[0] for r in runs for x in r["steps"]], list(range(1000)))
        self.assertEqual(sum(r["restored"] for r in runs), 1120)
        self.assertEqual(len({r["bank_bytes"] for r in runs}), 1)
        for j, r in enumerate(runs):
            p = f"main-31-{j:02}.npz"
            self.assertEqual(sha(p), r["sha"])
            with np.load(p) as d:
                self.assertEqual(d["keep"].nbytes, 524288)
                self.assertEqual(d["keys"].shape, (64,))
                if j != 10:
                    self.assertEqual(ahash(d["current"]), r["steps"][-1][-1])
        self.assertEqual(runs[9]["retained"], runs[10]["retained"])

    def test_selection(self):
        data = get("../phase13/items.json")
        runs = [get(f"main-31-{j:02}.json") for j in range(11)]
        best = 0
        for r in runs:
            for pt in r["trace"]:
                if not pt["t"]:
                    prev = r["retained"]
                    base = prev
                    continue
                scores = pt["candidate"]
                for k, v in scores.items():
                    self.assertEqual(metrics(data[k], v["scores"]), v)
                n = lost(data["guard_dev"], base["guard_dev"], scores["guard_dev"])
                if (
                    n * 20 < base["guard_dev"]["hits"]
                    and scores["dev"]["hits"] > prev["dev"]["hits"]
                ):
                    best = pt["t"]
                    prev = scores
                self.assertEqual(best, pt["selected"])
                self.assertEqual(
                    lost(data["guard"], base["guard"], prev["guard"]),
                    pt["saved"]["loss"],
                )
            self.assertEqual(prev, r["retained"])

    def test_paired(self):
        d = get("../phase13/items.json")
        d["blind"] = blind()
        for f in Path().glob("eval35-*.json"):
            seed = int(f.stem.split("-")[1])
            for name in ["4", "35"]:
                if not Path(f"eval{name}-{seed}.json").is_file():
                    continue
                z = get(f"eval{name}-{seed}.json")
                m = get(f"fit{name}-{seed}.json")
                self.assertEqual(indices(seed), m["indices"])
                self.assertTrue(z["rollback"])
                for result in z["results"].values():
                    for k, v in result.items():
                        self.assertEqual(len(d[k]), len(v["pred"]))
                        self.assertEqual(
                            v["hits"],
                            sum(
                                row["y"] == pred
                                for row, pred in zip(d[k], v["pred"], strict=True)
                            ),
                        )

    def test_report(self):
        summary = get("summary.json")
        self.assertEqual(len(summary["curve"]), 21)
        self.assertEqual(summary["restores"], 10)
        self.assertIn(summary["findings"], Path("晨报.md").read_text())
        self.assertIn(summary["findings"], Path("night.html").read_text())

    def test_guide_links(self):
        import re

        page = Path("night.html").read_text()
        links = re.findall(r'href="#([^"]+)"', page)
        self.assertTrue(
            {"speed", "blind", "resume", "transfer", "budget"}.issubset(links)
        )
        self.assertEqual(len(links), len(set(links)))
        for link in links:
            self.assertEqual(page.count(f'id="{link}"'), 1)
        self.assertIn("## 先看结论", Path("晨报.md").read_text())

    def test_preservation_objective(self):
        from protect import protected_fit

        rng = np.random.default_rng(39)
        x = rng.normal(size=(10, 20))
        anchor = rng.normal(size=(4, 20))
        y = rng.normal(size=10)
        solution = protected_fit(x, anchor, y)
        # Independent KKT solve of constrained ridge.
        gram = x.T @ x + 0.03 * np.sum(x * x) / len(x) * np.eye(20)
        system = np.block([[gram, anchor.T], [anchor, np.zeros((4, 4))]])
        expected = np.linalg.solve(system, np.r_[x.T @ y, np.zeros(4)])[:20]
        np.testing.assert_allclose(solution, expected, atol=1e-10)
        np.testing.assert_allclose(anchor @ solution, 0, atol=1e-10)

    def test_new_questions(self):
        from newcases import rows

        panel = rows()
        self.assertEqual(get("fresh.json"), panel)
        self.assertEqual(get("protection.json")["sha"], sha("fresh.json"))
        prior = {r["q"] for rr in get("../phase13/items.json").values() for r in rr}
        prior.update(r["q"] for r in stream() + blind())
        for key in ("novel", "retention"):
            self.assertEqual(len(panel[key]), 32)
            for v in panel[key]:
                self.assertNotIn(v["q"], prior)
                prior.add(v["q"])
            self.assertEqual([r["y"] for r in panel[key]], [1, 0] * 16)

    def test_new_results(self):
        panels = get("fresh.json")
        for p in Path().glob("preserve-*.json"):
            r = get(p)
            self.assertTrue(r["rollback"])
            self.assertEqual(r["sha"], sha("fresh.json"))
            self.assertEqual(r["meta"]["digest"], sha(p.with_suffix(".gguf")))
            self.assertEqual(r["meta"]["ix"], indices(r["seed"]))
            self.assertLess(r["meta"]["residue"], 0.001)
            for model in ("big", "small"):
                for result in r[model].values():
                    for k, v in result.items():
                        hits = [
                            row["y"] == pred
                            for row, pred in zip(panels[k], v["pred"], strict=True)
                        ]
                        self.assertEqual(sum(hits), v["hits"])
                        self.assertEqual(
                            sum(
                                x and y
                                for x, y in zip(hits[::2], hits[1::2], strict=True)
                            ),
                            v["pairs"],
                        )

    def test_arms_and_eligibility(self):
        for p in Path().glob("active-*-00.json"):
            seed = int(p.stem.split("-")[1])
            random = Path(f"randomorder-{seed}-00.json")
            if not random.exists():
                continue
            for f in (p, random):
                r = get(f)
                order = np.arange(1000)
                np.random.default_rng(seed + 2000).shuffle(order)
                self.assertEqual(len(r["steps"]), 400)
                for g in range(4):
                    actual = [s[0] for s in r["steps"] if s[0] // 250 == g]
                    self.assertEqual(
                        actual, order[order // 250 == g][: len(actual)].tolist()
                    )
        for p in Path().glob("scale4-*.json"):
            r = get(p)
            choices = [
                (v["hits"], -float(k))
                for k, v in r["dev"].items()
                if 20 * v["loss"] < v["originally"]
            ]
            self.assertEqual(-max(choices)[1], r["pick"])
        for p in Path().glob("sparse-*-00.json"):
            self.assertLessEqual(
                max(t.get("live_experts", 0) for t in get(p)["trace"]), 8
            )

    def test_course_budget(self):
        for p in Path().glob("coverage-*-00.json"):
            run = get(p)
            seed = run["seed"]
            self.assertIn(seed, range(40, 52))
            order = np.arange(1000)
            np.random.default_rng(seed + 2000).shuffle(order)
            ids = [step[0] for step in run["steps"]]
            self.assertEqual(len(ids), 400)
            self.assertEqual(len(set(ids)), 400)
            self.assertGreaterEqual(min(run["count"]), 64)
            for i in range(0, 400, 50):
                self.assertEqual(
                    [v // 250 for v in ids[i : i + 32]], list(range(4)) * 8
                )
            for g, n in enumerate(run["count"]):
                self.assertEqual(
                    [v for v in ids if v // 250 == g],
                    order[order // 250 == g][:n].tolist(),
                )

    def test_course_scores(self):
        panel = get("fresh.json")
        for p in Path().glob("schedule-*.json"):
            r = get(p)
            self.assertTrue(r["rollback"])
            self.assertEqual(r["tag"], sha("fresh.json"))
            self.assertEqual(
                set(r["results"]), {"base", "active", "randomorder", "coverage"}
            )
            for mode, state in r["results"].items():
                if mode != "base":
                    self.assertEqual(
                        r["snapshots"][mode], sha(f"{mode}-{r['seed']}-00.npz")
                    )
                for k, rows in panel.items():
                    self.assertEqual(metrics(rows, state[k]["scores"]), state[k])

    def test_matched_reservoir(self):
        from ordercheck import matched_steps

        for p in Path().glob("mix-*-00.json"):
            seed = int(p.stem.split("-")[1])
            keys = np.full(64, -1)
            planned = matched_steps(seed)
            for idx, slot, keep in planned:
                if keep:
                    keys[slot] = idx
            with np.load(p.with_suffix(".npz")) as z:
                np.testing.assert_array_equal(keys, z["keys"])
            path = Path(f"matched-{seed}-00.json")
            if path.exists():
                self.assertEqual(planned, [s[:3] for s in get(path)["steps"]])
                self.assertEqual(
                    get(path)["trace"][-1]["candidate"],
                    get(p)["trace"][-1]["candidate"],
                )
                with np.load(path.with_suffix(".npz")) as z:
                    np.testing.assert_array_equal(keys, z["keys"])

    def test_order_outcomes(self):
        from learn import refit

        for p in Path().glob("ordercheck-*.json"):
            r = get(p)
            self.assertEqual(r["tag"], sha("blind.json"))
            self.assertTrue(r["rollback"] and r["identical"])
            for mode, digest in r["snapshots"].items():
                path = f"{mode}-{r['seed']}-00.npz"
                self.assertEqual(digest, sha(path))
                with np.load(path) as z:
                    self.assertEqual(ahash(refit(dict(z))), r["common"])
                    self.assertEqual(z["keys"].tolist(), r["keys"])
            for state in r["results"].values():
                self.assertEqual(state, metrics(blind(), state["scores"]))

    def test_chart(self):
        import runpy
        from xml.etree import ElementTree as ET

        speed_bars = runpy.run_path(str(Path(__file__).with_name("view.py")))[
            "speed_bars"
        ]

        self.assertEqual(speed_bars([]), "")
        sample = [
            ["a&b 更新", 3, "96", "3.5", "2.1", "47.1"],
            ["模型 更新", 3, "96", "11.0", "4.2", "23.9"],
        ]
        root = ET.fromstring(speed_bars(sample))
        self.assertEqual(len(root.findall(".//rect")), 8)
        self.assertIn("a&b", "".join(root.itertext()))

    def test_live_switch(self):
        from types import SimpleNamespace

        import mlx.core as mx

        from live_gate import Switch, panel
        from route_gate import prototypes

        class Echo:
            def __call__(self, x, indices):
                return self.a.tolist()

        center, means = prototypes(np.eye(5, dtype="f"), np.arange(5))
        hook = SimpleNamespace(enabled=False)
        switch = Switch(Echo(), hook, center, means, [(3, 1, "miss")], [1], [2])
        self.assertEqual(switch(None, None), [1])
        self.assertFalse(switch.decisions)
        hook.enabled = True
        for i in range(5):
            hook.x = mx.array(np.eye(5, dtype="f")[i].reshape(1, 1, 5)).astype(
                mx.bfloat16
            )
            self.assertEqual(switch(None, None), [2] if i == 1 else [1])
        self.assertEqual(switch.decisions, [[i, i == 1] for i in range(5)])
        self.assertEqual(len(panel()), 64)
        for p, digest in get("live_plan.json")["inputs"].items():
            self.assertEqual(sha(p), digest)

    def test_live_records(self):
        from live_gate import panel
        from route_gate import choose

        queries = panel()
        for seed, slots in get("live_plan.json")["jobs"]:
            file = Path(f"live-{seed}-{slots}.json")
            if not file.exists():
                continue
            r = get(file)
            self.assertEqual(r["plan"], sha("live_plan.json"))
            self.assertEqual(
                (r["seed"], r["slots"], r["chunk"]),
                (seed, slots, 16 if slots == 128 else 7),
            )
            self.assertEqual(r["offline_record"], sha(f"route-{seed}.json"))
            self.assertTrue(r["rollback"])
            self.assertTrue(r["same_tails"])
            ref = get(f"route-{seed}.json")
            self.assertEqual(r["before"]["scores"], r["after"]["scores"])
            self.assertEqual(set(r["branches"]), set(ref["results"]))
            for b, arm in r["branches"].items():
                expected = ref["results"][b]
                mask = choose("detected", r["routes"], expected["alerts"])
                self.assertEqual(len(arm["scores"]), 64)
                self.assertEqual(len(arm["seconds"]), 64)
                self.assertGreater(min(arm["seconds"]), 0)
                self.assertTrue(arm["hidden_equal"])
                self.assertEqual(
                    arm["decisions"],
                    [[c, d] for c, d in zip(r["routes"], mask, strict=True)],
                )
                self.assertEqual(
                    arm["expected"],
                    [
                        (arm["current"] if d else r["before"]["scores"])[j]
                        for j, d in enumerate(mask)
                    ],
                )
                self.assertEqual(
                    arm["offline"],
                    [
                        expected["arms"]["detected"][k]["scores"][i]
                        for k, i, _, _ in queries
                    ],
                )
                self.assertEqual(arm["scores"], arm["expected"])
                if slots == 128:
                    self.assertEqual(arm["scores"], arm["offline"])

    def test_paired_outcomes(self):
        from live_gate import panel
        from live_summary import paired_outcomes

        rows, _ = paired_outcomes()
        if not rows:
            return
        self.assertEqual(len(rows), 6)
        for row in rows:
            a, n = map(int, row[2].split("/"))
            b, m = map(int, row[6].split("/"))
            self.assertEqual(n, m)
            self.assertEqual(b - a, row[3] - row[4])
            self.assertEqual(b - a, int(row[5]))
        for seed in get("route_plan.json")["seeds"]:
            ref = get(f"route-{seed}.json")["results"]
            for b, arm in get(f"live-{seed}-128.json")["branches"].items():
                self.assertEqual(
                    arm["current"],
                    [ref[b]["arms"]["all"][k]["scores"][i] for k, i, _, _ in panel()],
                )
        self.assertEqual(rows[1][2:7], ["24/64", 3, 2, "+1", "25/64"])
        self.assertEqual(rows[5][2:7], ["9/32", 2, 3, "-1", "8/32"])

    def test_routing_diagnosis(self):
        import runpy
        from xml.etree import ElementTree as ET

        from live_summary import diagnostic
        from route_summary import summarize

        rows, matrix, _ = diagnostic()
        measured, _ = summarize()
        if not rows or rows[0][1] != measured[-1][1]:
            return
        self.assertEqual(rows[0][1:], [measured[-1][i] for i in (1, 3, 5, 6, 7, 8, 9)])
        self.assertEqual(rows[-1][-2], "0.00%")
        self.assertEqual(sum(sum(row[1:]) for row in matrix), 96 * rows[0][1] // 4)
        chart = runpy.run_path(str(Path(__file__).with_name("view.py")))["matrix_chart"]
        self.assertEqual(len(ET.fromstring(chart(matrix)).findall(".//td[@title]")), 25)

    def test_route_protocol(self):
        from route_cases import cases
        from route_gate import choose, classify, prototypes, teach, vector
        from route_summary import effect

        plan = get("route_plan.json")
        for name, digest in plan["inputs"].items():
            self.assertEqual(sha(name), digest)
        inputs = cases()
        self.assertEqual(inputs, get("route_cases.json"))
        prior = {x["q"] for x in stream() + blind() + get("online_panel.json")}
        for f in (
            "../phase13/items.json",
            "drift_panel.json",
            "polarity.json",
            "fresh.json",
        ):
            prior.update(x["q"] for rows in get(f).values() for x in rows)
        new = {x["q"] for rows in inputs.values() for x in rows}
        self.assertEqual(len(new), 48)
        self.assertFalse(prior & new)
        self.assertEqual([len(v) for v in inputs.values()], [32, 32, 16])
        for a, b in zip(inputs["same"], inputs["other"], strict=True):
            self.assertNotEqual(a["question"], b["question"])
            self.assertEqual({**a, "question": b["question"]}, b)
        for seed in plan["seeds"]:
            items, groups = teach(seed)
            self.assertFalse(new & {r["q"] for r in items})
            self.assertEqual(np.bincount(groups).tolist(), [32] * 5)
        raw = np.array([[0x3F80, 0xC000]], dtype=np.uint16)
        self.assertEqual(vector(raw).tolist(), [[1, -2]])
        x = np.eye(5, dtype=np.float32)
        self.assertEqual(classify(x, *prototypes(x, np.arange(5))), list(range(5)))
        self.assertEqual(
            choose("detected", list(range(5)), [(8, 1, "pair"), (42, 3, "miss")]),
            [False] * 3 + [True, False],
        )
        self.assertEqual(
            choose("rotate", list(range(5)), [(42, 3, "miss")]), [True] + [False] * 4
        )
        inputs["guard"] = get("../phase13/items.json")["guard"]
        before = {
            k: {"pred": [r["y"] for r in rows], "hits": len(rows)}
            for k, rows in inputs.items()
        }
        changed = {
            k: {
                "pred": [
                    r["y"] ^ int(k in ("same", "other") and r["group"] == 1)
                    for r in rows
                ]
            }
            for k, rows in inputs.items()
        }
        self.assertEqual(
            effect(inputs, before, before, changed, 1),
            [8, 8, 4, 8, 8, 4, 0, 0, 0, 0, 0],
        )

    def test_route_records(self):
        from change_alarm import detect, feedback
        from route_gate import choose, classify, prototypes, teach, vector

        for seed in get("route_plan.json")["seeds"]:
            p = Path(f"route-{seed}.json")
            if not p.exists():
                continue
            rec = get(p)
            self.assertEqual(rec["plan"], sha("route_plan.json"))
            self.assertEqual(rec["sha"], sha(p.with_suffix(".npz")))
            self.assertEqual(rec["verified"], 36)
            self.assertTrue(rec["rollback"])
            data = {
                **get("route_cases.json"),
                "guard": get("../phase13/items.json")["guard"],
            }
            with np.load(p.with_suffix(".npz")) as z:
                center, means = prototypes(vector(z["train"]), teach(seed)[1])
                self.assertEqual(rec["prototype_bytes"], center.nbytes + means.nbytes)
                np.testing.assert_allclose(center, z["center"], atol=1e-6)
                np.testing.assert_allclose(means, z["means"], atol=1e-6)
                for k, rows in data.items():
                    routes = classify(vector(z[k]), center, means)
                    self.assertEqual(routes, rec["routes"][k])
                    self.assertEqual(
                        metrics(rows, rec["factory"][k]["scores"]), rec["factory"][k]
                    )
            for b, res in rec["results"].items():
                self.assertEqual(
                    res["alerts"], [list(x) for x in detect(feedback(seed, b))]
                )
                weights = Path(f"drift-{seed}-{b}-10.npz")
                self.assertEqual(rec["sources"][b], sha(weights))
                arms = res["arms"]
                self.assertEqual(
                    arms["all"]["guard"],
                    get(weights.with_suffix(".json"))["results"]["guard"],
                )
                self.assertEqual(arms["keep"], rec["results"]["same"]["arms"]["keep"])
                for method, results in arms.items():
                    for k, state in results.items():
                        use = choose(method, rec["routes"][k], res["alerts"])
                        expected = [
                            arms["all" if enabled else "keep"][k]["scores"][i]
                            for i, enabled in enumerate(use)
                        ]
                        self.assertEqual(metrics(data[k], expected), state)

    def test_observed_decisions(self):
        import runpy
        from xml.etree import ElementTree as ET

        from drift_summary import walkthrough

        decisions = runpy.run_path(str(Path(__file__).with_name("view.py")))[
            "decisions"
        ]
        groups = walkthrough()
        self.assertEqual(decisions([]), "")
        for g in groups:
            self.assertEqual(len(g["rows"]), 8)
            self.assertEqual([r["initial"] for r in g["rows"]], [1, 0] * 4)
            root = ET.fromstring(decisions([g]))
            self.assertEqual(len(root.findall(".//table")), 2)
            self.assertEqual(len(root.findall(".//td[@title]")), 48)
            for key, table in zip(
                ("same", "paraphrase"), root.findall(".//table"), strict=True
            ):
                for row, element in zip(
                    g["rows"], table.findall("tbody/tr"), strict=True
                ):
                    a, b = row["scores"][key][-1]
                    text = element.findall("td")[-1].text
                    self.assertTrue(text.endswith("是" if b > a else "否"))
                    self.assertEqual(text.startswith("✓"), (b > a) != row["initial"])

    def test_change_alerts(self):
        from change_alarm import detect, feedback
        from drift import teaching

        self.assertEqual(sha("change_alarm.py"), get("alarm_plan.json")["code"])
        a = (1, [1, 0], [[0, 1], [1, 0]])
        b = (1, [0, 1], [[0, 1], [1, 0]])
        tie = (1, [1, 0], [[1, 1], [1, 1]])
        self.assertEqual(detect([a] * 20 + [tie] * 20), [])
        self.assertEqual(
            detect([a] * 20 + [b] * 20), [(28, 1, "miss"), (30, 1, "pair")]
        )
        self.assertEqual(
            detect([a] * 11 + [b] * 20 + [a] * 10 + [b] * 20),
            [(19, 1, "miss"), (21, 1, "pair"), (49, 1, "miss"), (51, 1, "pair")],
        )
        for seed, key, j in get("drift_plan.json")["schedule"]:
            if j != 10 or not Path(f"drift-{seed}-{key}-10.json").exists():
                continue
            seq = list(feedback(seed, key))
            self.assertEqual(len(seq), 1000)
            for phase in range(1, 11):
                steps, _ = teaching(seed, "same" if phase <= 5 else key, phase)
                for step, (course, labels, _) in zip(
                    steps, seq[(phase - 1) * 100 : phase * 100], strict=True
                ):
                    self.assertEqual(labels, [r["y"] for r in step["rows"]])
                    self.assertEqual(course, step["rows"][0]["group"])

    def test_end_projection(self):
        from consolidate_online import consolidate
        from transfer_test import matrix

        rng = np.random.default_rng(911)
        x = {
            "ids": np.tile(np.arange(8), (32, 1)),
            "x": rng.standard_normal((32, 8, 512)),
            "p": rng.uniform(0, 1, (32, 8)),
        }
        raw = rng.standard_normal((256, 512)).astype("f")
        values, info = consolidate(raw, x)
        design = matrix(x, np.arange(8))
        q, _ = np.linalg.qr(design.T)
        start = raw[:8].astype("d").ravel()
        expected = start - q @ (q.T @ start)
        self.assertEqual(info["rank"], 32)
        np.testing.assert_allclose(values["projected"][:8].ravel(), expected, atol=1e-6)
        np.testing.assert_array_equal(values["projected"][8:], raw[8:])
        self.assertLess(np.linalg.norm(values["matched"]), np.linalg.norm(raw))
        np.testing.assert_allclose(
            np.linalg.norm(values["projected"]),
            np.linalg.norm(values["matched"]),
            rtol=1e-5,
        )

    def test_consolidation_records(self):
        from consolidate_online import consolidate, load_delta
        from consolidation_summary import aligned
        from drift import panel

        spec = get("consolidate_plan.json")
        for file, digest in spec["sources"].items():
            self.assertEqual(digest, sha(file))
        data = {**panel(), **get("fresh.json")}
        base = {key: {"pred": [r["y"] for r in rows]} for key, rows in data.items()}
        target = {
            key: {
                "pred": [
                    r["y"] ^ int(r["group"] == 1 and key not in ("guard", "retention"))
                    for r in rows
                ]
            }
            for key, rows in data.items()
        }
        self.assertEqual(
            aligned(data, base, base, target, 1), [8, 8, 8, 4, 4, 0, 0, 0, 0, 0]
        )
        for seed in spec["seeds"]:
            file = Path(f"consolidate-{seed}.json")
            if not file.exists():
                continue
            rec = get(file)
            self.assertEqual(rec["verified"], 120)
            self.assertTrue(rec["rollback"])
            self.assertEqual(rec["plan"], sha("consolidate_plan.json"))
            self.assertEqual(rec["sha"], sha(file.with_suffix(".npz")))
            with np.load(file.with_suffix(".npz")) as archive:
                x = {k: archive[k] for k in ("x", "p", "ids")}
                for b in spec["branches"]:
                    raw, meta = load_delta(seed, b)
                    all_weights, info = consolidate(raw, x)
                    self.assertEqual(rec["details"][b]["source"], meta["sha"])
                    self.assertEqual(info["rank"], 32)
                    for name in ("projected", "matched"):
                        np.testing.assert_allclose(
                            all_weights[name], archive[f"{b}_{name}"], atol=1e-7
                        )
                    for key, value in meta["results"].items():
                        self.assertEqual(rec["results"][b]["raw"][key], value)
                    for arm in [rec["factory"], *rec["results"][b].values()]:
                        for key, rows in data.items():
                            self.assertEqual(
                                metrics(rows, arm[key]["scores"]), arm[key]
                            )

    def test_before_feedback(self):
        from lesson_scores import factory, segment

        raw = factory()
        self.assertEqual(raw, get("lesson_factory.json")["scores"])
        lessons = get("stream.json")
        self.assertEqual([r["y"] for r in lessons], [1, 0] * 1000)
        for path in Path().glob("drift-*-same-*.json"):
            steps = get(path)["trace"]
            ix = [step["id"] * 2 + j for step in steps for j in range(2)]
            rows = [lessons[i] for i in ix]
            base = metrics(rows, [raw[i] for i in ix])
            now = metrics(rows, [score for step in steps for score in step["score"]])
            self.assertEqual(
                segment(steps, raw),
                [base["hits"], now["hits"], base["paired"], now["paired"]],
            )

    def test_signed_graph(self):
        import runpy
        from xml.etree import ElementTree as ET

        graph = runpy.run_path(str(Path(__file__).with_name("view.py")))["graph"]
        c = [{"t": 100, "y": -4}, {"t": 200, "y": 0}, {"t": 300, "y": 4}]
        chart = graph(c, [("变化", "#5846cc", lambda v: v["y"])], 4, "", floor=-4)
        root = ET.fromstring("<div>" + chart + "</div>")
        self.assertEqual(
            [float(p.get("cy")) for p in root.findall(".//circle")], [224, 125, 26]
        )

    def test_capacity_plan(self):
        import runpy

        from capacity_summary import compare
        from incremental import curriculum

        mod = runpy.run_path(str(Path(__file__).with_name("capacity.py")))
        inputs, jobs = mod["inputs"], mod["jobs"]
        plan = get("capacity_plan.json")
        self.assertEqual(inputs(), plan["inputs"])
        self.assertEqual([list(job) for job in jobs()], plan["schedule"])
        self.assertEqual(plan["chunk"], 7)
        for i in range(3):
            self.assertEqual({slots for _, slots in jobs()[i::3]}, {56, 86, 128})
        panels = {
            "novel": get("online_panel.json"),
            "guard": get("../phase13/items.json")["guard"],
        }
        ref = get("onlinecheck-39.json")
        a = {"trace": ref["continuous"], "results": ref["results"]["continuous"]}
        self.assertEqual(compare(a, a), (64, 112))
        b = {"trace": ref["continuous"].copy(), "results": ref["results"]["continuous"]}
        b["trace"][0] = {**b["trace"][0], "hash": "different"}
        self.assertEqual(compare(a, b), (63, 112))
        for seed, slots in jobs():
            f = Path(f"capacity-{seed}-{slots}.json")
            if not f.exists():
                continue
            rec = get(f)
            self.assertEqual(
                (rec["seed"], rec["slots"], rec["chunk"]), (seed, slots, 7)
            )
            self.assertEqual(rec["plan"], sha("capacity_plan.json"))
            self.assertEqual(rec["sha"], sha(f.with_suffix(".npz")))
            self.assertEqual(rec["factory"], rec["reset"])
            self.assertGreater(rec["seconds"], 0)
            self.assertGreaterEqual(
                rec["memory"]["peak_physical"], rec["training_memory"]["peak_physical"]
            )
            self.assertEqual(
                [(s["id"], s["reverse"]) for s in rec["trace"]],
                [(s["id"], s["inverse"]) for s in curriculum(seed)],
            )
            with np.load(f.with_suffix(".npz")) as z:
                self.assertEqual(z.files, ["delta"])
                self.assertEqual(z["delta"].nbytes, 524288)
                self.assertEqual(ahash(z["delta"]), rec["trace"][-1]["hash"])
            for k, rows in panels.items():
                state = rec["results"][k]
                self.assertEqual(metrics(rows, state["scores"]), state)

    def test_drift_courses(self):
        from drift import teaching
        from drift_plan import BRANCHES, SEEDS, order, panel, parent, schedule
        from incremental import questions

        plan = get("drift_plan.json")
        self.assertEqual(plan["schedule"], [list(x) for x in schedule()])
        self.assertEqual(len(plan["schedule"]), 60)
        for src, key in (
            ("stream.json", "stream"),
            ("drift_panel.json", "panel"),
            ("incremental.py", "update"),
            ("online_plan.json", "params"),
            ("../phase13/items.json", "old"),
        ):
            self.assertEqual(sha(src), plan[key])
        self.assertEqual(get("drift_panel.json"), panel())
        known = {r["q"] for r in stream() + blind() + get("online_panel.json")}
        for family in ["fresh.json", "polarity.json", "../phase13/items.json"]:
            known.update(r["q"] for group in get(family).values() for r in group)
        direct, other = panel().values()
        self.assertEqual(len(direct), 32)
        facts = {r["q"] for r in direct}
        self.assertEqual(len(facts), 32)
        self.assertFalse(known & facts)
        for a, b in zip(direct, other, strict=True):
            self.assertNotEqual(a["question"], b["question"])
            self.assertEqual({**a, "question": b["question"]}, b)
        data = get("stream.json")
        self.assertNotEqual(order(SEEDS[0]), order(SEEDS[1]))
        for seed in SEEDS:
            seq = order(seed)
            self.assertEqual(sorted(seq), list(range(1000)))
            for j in range(1, 11):
                base, flips = teaching(seed, "same", j)
                self.assertEqual(flips, 0)
                self.assertEqual(
                    [item["id"] for item in base], seq[(j - 1) * 100 : j * 100]
                )
                for i in range(0, 100, 4):
                    self.assertEqual(
                        {item["rows"][0]["group"] for item in base[i : i + 4]},
                        set(range(4)),
                    )
                for item in base:
                    k = item["id"] * 2
                    self.assertEqual(item["rows"], data[k : k + 2])
                if j <= 5:
                    continue
                for key in BRANCHES[1:]:
                    alt, flips = teaching(seed, key, j)
                    self.assertEqual(flips, 25)
                    prev = "same" if j == 6 else key
                    self.assertEqual(
                        parent(seed, key, j), f"drift-{seed}-{prev}-{j - 1:02}.json"
                    )
                    for a, b in zip(base, alt, strict=True):
                        self.assertEqual(a["id"], b["id"])
                        mask = int(a["rows"][0]["group"] == int(key[-1]))
                        self.assertEqual(
                            list(questions(b, False)),
                            [{**r, "y": r["y"] ^ mask} for r in questions(a, False)],
                        )

    def test_drift_effect(self):
        from drift import panel
        from drift_summary import effect

        data = panel()
        base = {k: {"pred": [r["y"] for r in rows]} for k, rows in data.items()}
        for course in range(4):
            targeted = {
                k: {
                    "pred": [
                        r["y"] ^ int(k != "guard" and r["group"] == course)
                        for r in rows
                    ]
                }
                for k, rows in data.items()
            }
            self.assertEqual(
                effect(data, base, targeted, course), [0, 8, 8, 4, 0, 8, 8, 4, 0, 0, 0]
            )
            self.assertEqual(effect(data, base, base, course), [0] * 11)

    def test_drift_records(self):
        from plastic22 import ZERO

        from common_night import WORK
        from drift import panel, teaching
        from drift_plan import parent

        data = panel()
        if Path("drift_ref.json").exists():
            ref = get("drift_ref.json")
            self.assertEqual(ref["sha"], sha(WORK / "drift-test-tails.npz"))
            self.assertEqual(ref["tag"], sha("drift_plan.json"))
            for k, state in ref["results"].items():
                self.assertEqual(metrics(data[k], state["scores"]), state)
        for path in Path().glob("drift-*.json"):
            item = get(path)
            seed, key, j = item["seed"], item["branch"], item["stage"]
            self.assertEqual(path.name, f"drift-{seed}-{key}-{j:02}.json")
            self.assertEqual(item["plan"], sha("drift_plan.json"))
            self.assertEqual(item["parent"], parent(seed, key, j))
            self.assertEqual(item["restored"], 24)
            self.assertEqual(item["verified"], 112 if j in (5, 10) else 24)
            steps, n = teaching(seed, key, j)
            self.assertEqual(n, item["flips"])
            self.assertEqual([x["id"] for x in item["trace"]], [x["id"] for x in steps])
            if item["parent"]:
                prior = get(item["parent"])
                self.assertNotEqual(prior["pid"], item["pid"])
                self.assertEqual(prior["trace"][-1]["hash"], item["start"])
            else:
                self.assertEqual(item["start"], ahash(ZERO))
            file = path.with_suffix(".npz")
            self.assertEqual(sha(file), item["sha"])
            with np.load(file) as z:
                self.assertEqual(z.files, ["delta"])
                self.assertEqual(z["delta"].nbytes, 524288)
                self.assertEqual(ahash(z["delta"]), item["trace"][-1]["hash"])
            self.assertEqual(set(item["results"]), set(data))
            for k, state in item["results"].items():
                self.assertEqual(metrics(data[k], state["scores"]), state)

    def test_online_split(self):
        from incremental import PLAN, curriculum, questions
        from online_panel import INVERSE, panel

        self.assertEqual(PLAN["inverse"], INVERSE)
        self.assertEqual(get("online_panel.json"), panel())
        self.assertEqual(sha("online_panel.json"), PLAN["new"])
        old = {r["q"] for r in stream() + blind()}
        for family in ["fresh.json", "polarity.json", "../phase13/items.json"]:
            old.update(r["q"] for group in get(family).values() for r in group)
        self.assertEqual(len(panel()), 64)
        self.assertEqual(len({row["q"] for row in panel()}), 32)
        self.assertFalse(old & {row["q"] for row in panel()})
        self.assertEqual([row["y"] for row in panel()], [1, 0, 0, 1] * 16)
        for seed in PLAN["seeds"]:
            lessons = curriculum(seed)
            self.assertEqual(len({s["id"] for s in lessons}), 64)
            self.assertEqual(
                sorted(s["id"] * 2 for s in lessons), sorted(indices(seed)[::2])
            )
            for j in (0, 1):
                half = get(f"teaching-{seed}-{j}.json")
                self.assertEqual(lessons[j * 32 : j * 32 + 32], half)
                for g in range(4):
                    self.assertEqual(sum(s["inverse"] for s in half[g::4]), 4)
                for step in half:
                    direct = list(questions(step, False))
                    mix = list(questions(step, True))
                    self.assertEqual([r["q"] for r in direct], [r["q"] for r in mix])
                    self.assertEqual(
                        [r["y"] for r in mix], [0, 1] if step["inverse"] else [1, 0]
                    )

    def test_online_one_step(self):
        from plastic22 import ZERO, fit

        from incremental import update
        from transfer_test import examples

        z, y = examples(39)
        one = {k: v[:2] if k != "direction" else v for k, v in z.items()}
        expected = fit(z, np.arange(2), y[:2]) * 0.5
        a = ZERO.copy()
        update(a, one, y[:2])
        np.testing.assert_allclose(a, expected, atol=1e-8, rtol=1e-5)
        self.assertGreater(np.linalg.norm(a), 0)
        self.assertLessEqual(a.any(axis=1).sum(), 16)

    def test_online_records(self):
        from incremental import PLAN

        panel = get("online_panel.json")
        guard = get("../phase13/items.json")["guard"]
        for seed in PLAN["seeds"]:
            parts = []
            for j in (0, 1):
                f = Path(f"online-{seed}-{j}.json")
                if not f.exists():
                    continue
                r = get(f)
                parts.append(r)
                self.assertEqual(r["sha"], sha(f.with_suffix(".npz")))
                self.assertEqual(r["lesson"], sha(f"teaching-{seed}-{j}.json"))
                self.assertEqual(r["plan"], sha("online_plan.json"))
                with np.load(f.with_suffix(".npz")) as z:
                    self.assertEqual(z.files, ["delta"])
                    self.assertEqual(z["delta"].nbytes, 524288)
                    self.assertEqual(ahash(z["delta"]), r["trace"][-1]["hash"])
                self.assertEqual(len(r["trace"]), 32)
                self.assertEqual(len(r["factory"]), 32)
                self.assertEqual(len(r["scores"]), 32)
                self.assertTrue(all(len(row["ids"]) <= 16 for row in r["trace"]))
            file = Path(f"onlinecheck-{seed}.json")
            if not file.exists():
                continue
            c = get(file)
            self.assertEqual(len({x["pid"] for x in [*parts, c]}), 3)
            self.assertEqual(c["restored"], parts[0]["scores"] == parts[1]["restored"])
            self.assertEqual(
                c["same_steps"],
                c["continuous"] == parts[0]["trace"] + parts[1]["trace"],
            )
            self.assertEqual(
                c["exact"], parts[1]["digest"] == c["continuous"][-1]["hash"]
            )
            self.assertTrue(c["rollback"])
            for arm in c["results"].values():
                for k, rows in [("novel", panel), ("guard", guard)]:
                    self.assertEqual(arm[k], metrics(rows, arm[k]["scores"]))

    def test_answer_shift(self):
        import runpy
        from xml.etree import ElementTree as ET

        from cross_summary import split_accuracy

        rows = blind()
        yes = [1] * 64
        truth = [q["y"] for q in rows]
        self.assertEqual(split_accuracy(rows, yes), [100, 0, 100, 0, 32, 0])
        self.assertEqual(split_accuracy(rows, truth), [100, 100, 50, 32, 0, 0])
        self.assertEqual(
            split_accuracy(rows, [1 - x for x in truth]), [0, 0, 50, 0, 0, 32]
        )
        chart = runpy.run_path(str(Path(__file__).with_name("view.py")))["answer_chart"]
        samples = get("summary.json")["response_rows"]
        root = ET.fromstring(chart(samples))
        self.assertEqual(len(root.findall(".//rect")), len(samples) * 2)

    def test_polarity_lock(self):
        from cross_summary import passes, stats
        from polarity import panel
        from transfer_test import panels

        d = panels()
        locked = panel()
        prior = {r["q"] for rr in get("../phase13/items.json").values() for r in rr}
        prior.update(r["q"] for r in stream() + blind())
        prior.update(r["q"] for rr in get("fresh.json").values() for r in rr)
        for key, rows in locked.items():
            self.assertEqual(rows, d[key])
            self.assertEqual(len(rows), 64)
            for i in range(0, 64, 4):
                a, b, c, e = rows[i : i + 4]
                self.assertEqual([r["y"] for r in [a, b, c, e]], [1, 0, 0, 1])
                self.assertEqual(a["q"], c["q"])
                self.assertEqual(b["q"], e["q"])
                self.assertNotEqual(a["question"], c["question"])
                for row in (a, b):
                    self.assertNotIn(row["q"], prior)
                    prior.add(row["q"])
        perfect = {k: {"pred": [r["y"] for r in group]} for k, group in d.items()}
        constant = {k: {"pred": [1] * len(group)} for k, group in d.items()}
        good = stats(d, perfect, perfect)
        bad = stats(d, perfect, constant)
        self.assertEqual(good, (32, 32, 64, 16, 64, 0, 64, 0))
        self.assertEqual(bad[:6], (16, 16, 32, 0, 32, 50))
        self.assertTrue(passes(good, bad))
        self.assertFalse(passes(bad, good))
        self.assertFalse(passes([32, 32, 64, 16, 64, 5], bad))

    def test_moe_projection(self):
        from plastic22 import fit

        from transfer_test import examples, matrix, solve

        z, y = examples(39)
        a = fit(z, np.arange(len(y)), y)
        with np.load("pair35-39.npz") as archive:
            np.testing.assert_array_equal(a, archive["a"])
        top = np.sort(np.argsort(np.linalg.norm(a, axis=1))[-8:])
        anchors = {k: z[k][:32] for k in ("x", "p", "ids")}
        w, info = solve(z, y, anchors, top)
        self.assertLess(info["residue"], 0.001)
        self.assertEqual(info["rank"], 32)
        self.assertEqual(np.where(w.any(axis=1))[0].tolist(), top.tolist())
        raw = (
            z["x"][:32].astype(float)
            * z["p"][:32, :, None].astype(float)
            * w[z["ids"][:32]]
        ).sum(axis=(1, 2))
        np.testing.assert_allclose(
            raw, matrix(anchors, top) @ w[top].ravel(), atol=1e-10
        )

    def test_cross_checks(self):
        from transfer_test import panels

        d = panels()
        for p in Path().glob("cross*-*.json"):
            r = get(p)
            size = "35B" if p.name.startswith("cross35-") else "4B"
            self.assertEqual(
                set(r["results"]), set(get("polarity_plan.json")["arms"][size])
            )
            self.assertTrue(r["rollback"])
            self.assertEqual(r["panel"], sha("polarity.json"))
            if size == "35B":
                with np.load(p.with_suffix(".npz")) as z:
                    self.assertLessEqual(int(z["eight"].any(axis=1).sum()), 8)
                    self.assertLess(
                        max(v["residue"] for v in r["meta"].values()), 0.001
                    )
            else:
                self.assertEqual(r["digest"], sha(f"preserve-{r['seed']}.gguf"))
            for state in r["results"].values():
                for k, rows in d.items():
                    hits = [
                        row["y"] == v
                        for row, v in zip(rows, state[k]["pred"], strict=True)
                    ]
                    self.assertEqual(sum(hits), state[k]["hits"])
                    if size == "35B":
                        self.assertEqual(metrics(rows, state[k]["scores"]), state[k])
                    else:
                        self.assertEqual(
                            sum(
                                a and b
                                for a, b in zip(hits[::2], hits[1::2], strict=True)
                            ),
                            state[k]["pairs"],
                        )

    def test_speed_control(self):
        from throughput import PLAN, sequence

        orders = PLAN["slot_orders"]
        for order in [*orders, *zip(*orders, strict=True)]:
            self.assertEqual(sorted(order), [56, 86, 108, 128])
        for i in range(4):
            self.assertEqual(
                set(sequence(i)),
                {(k, n) for k in ("base", "trained") for n in range(3)},
            )
        for size in ("4", "35"):
            for path in Path().glob(f"decode{size}-*.json"):
                r = get(path)
                self.assertEqual(r["protocol"], sha("decode_plan.json"))
                self.assertEqual(r["digest"], get(f"fit{size}-31.json")["digest"])
                block, j = divmod(r["seed"] - PLAN["start"], 4)
                self.assertEqual(r["block"], block)
                self.assertEqual(r["slots"], orders[block][j] if size == "35" else 0)
                self.assertEqual(
                    [(s["arm"], s["question"]) for s in r["rows"]], sequence(block)
                )
                for item in r["rows"]:
                    self.assertGreater(item["seconds"], 0)
                    self.assertTrue(0 < item["count"] <= 96)
                    if size == "35":
                        self.assertEqual(item["count"], len(item["ids"]))
                        self.assertEqual(
                            item["decode"]["unique_requests"], 320 * (item["count"] - 1)
                        )
                        self.assertAlmostEqual(
                            item["tps"],
                            (item["count"] - 1) / (item["seconds"] - item["first_s"]),
                        )
                    else:
                        self.assertEqual(item["count"], item["timings"]["predicted_n"])

    def test_page_replicates(self):
        main = get("main-31-10.json")
        for p in Path().glob("extra-*.json"):
            r = get(p)
            self.assertEqual(r["sha"], main["sha"])
            matched = sum(
                a == b
                for k, pairs in r["scores"].items()
                for a, b in zip(pairs, main["retained"][k]["scores"], strict=True)
            )
            self.assertEqual(matched, r["match"])
            self.assertEqual(len(r["measurements"]), 4)
        if Path("prefill.json").exists():
            sample = get("prefill.json")
            self.assertEqual(sample["digest"], main["sha"])
            for length, v in sample["comparisons"].items():
                ref = get(f"extra-{v['ref']}.json")
                self.assertEqual(min(16, ref["slots"] // 8), int(length))
                self.assertEqual(
                    v["equal"],
                    sum(
                        a == b
                        for k, pairs in v["scores"].items()
                        for a, b in zip(pairs, ref["scores"][k], strict=True)
                    ),
                )
