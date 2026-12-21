"""Test the same live scheduler used by the interactive study. No external effects."""

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase3"))
from cycle import Sampler

from study import Study, training


def run(four=True):
    sampler = Sampler()
    sampler.phase = "setup"
    sampler.worker.start()
    report = {"model": "4B" if four else "9B", "probes": []}
    with tempfile.TemporaryDirectory() as td:
        s = Study(td, four=four)

        def wait(pred):
            with s.cv:
                if (
                    not s.cv.wait_for(
                        lambda: pred() or s.info["mode"].startswith("失败"), timeout=180
                    )
                    or not pred()
                ):
                    raise RuntimeError(str(s.state()["info"]))

        def probe(q):
            start = time.monotonic()
            s.action("preview", dict(text=q))
            wait(lambda: not s.busy)
            result = s.state()["result"]
            assert "names" in result, result
            report["probes"].append(
                dict(duration=round(time.monotonic() - start, 3), **result)
            )
            print(report["probes"][-1], flush=True)
            return result

        dated = "明天提醒我取快递。"
        timed = "明天下午三点提醒我取快递。"
        try:
            sampler.phase = "before"
            s.action("choose", dict(name="n64"))
            before = [probe(q) for q in (dated, timed)]
            old = s.rt.proc
            sampler.phase = "learning"
            s.action("fit", dict(labels=[1 - y for _, _, y in training()]))
            wait(lambda: s.info["layer"] >= 7)
            assert old.poll() is not None
            sampler.phase = "interrupt"
            probe(dated)
            assert s.info["pauses"] == 1
            sampler.phase = "resume"
            wait(lambda: s.job is None)
            assert s.info["completed"] == 1, s.info
            assert s.index.active() == "n64"
            versions = {v["name"]: v["sha"] for v in s.index.versions()}
            report["same_digest"] = versions["v1"] == versions["reverse"]
            path = Path(s.index.resolve("v1"))
            report["resume"] = json.loads((path.parent / "versions.json").read_text())[
                "offset"
            ]
            assert not (path.parent / "checkpoint.npz").exists()
            sampler.phase = "reversed"
            s.action("choose", dict(name="v1"))
            for q in (dated, timed):
                probe(q)
            sampler.phase = "undo"
            s.action("undo", {})
            after = [probe(q) for q in (dated, timed)]
            report["same_outputs"] = before == after
            report["runtime"] = s.rt.snapshot()
            report["events"] = s.events
            exit_at = next(
                i for i, e in enumerate(s.events) if e["event"] == "trainer_exited"
            )
            request, exited, fg, done, resume = s.events[exit_at - 1 : exit_at + 4]
            assert [e["event"] for e in (request, exited, fg, done, resume)] == [
                "request",
                "trainer_exited",
                "preview_start",
                "preview_end",
                "train_start",
            ]
            assert report["resume"] == exited["layer"] == resume["layer"]
            report["yield_seconds"] = round(exited["t"] - request["t"], 3)
            report["preview_seconds"] = round(done["t"] - request["t"], 3)
        finally:
            s.shutdown()
            sampler.end.set()
            sampler.worker.join()
        if sampler.error:
            raise sampler.error
        report["memory"] = sampler.peaks
        report["peak"] = max(s["combined"] for s in sampler.peaks.values())
        Path("preempt4.json" if four else "preempt9.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )
        print(
            {
                k: v
                for k, v in report.items()
                if k not in ("events", "probes", "memory")
            },
            flush=True,
        )
        assert report["same_digest"] and report["same_outputs"]


if __name__ == "__main__":
    run("--nine" not in sys.argv)
