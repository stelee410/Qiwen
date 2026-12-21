"""Independent reload across paging budgets. Matched forced tokens, no context reuse."""

import os
import sys
import time

import mlx.core as mx
import numpy as np
from bench import make_prompt_cache, usage
from capture22 import read
from compact21 import Compact
from plastic22 import ZERO, Brain, Delta

from common_night import check, get, save, sha, stamp


class Sized(Brain):
    def __init__(self, slots):
        Compact.__init__(self, slots)
        self.delta = Delta(self)
        self.patch.op = self.delta


def forced(m, ids):
    cache = make_prompt_cache(m.model)
    logits = []
    for i, tok in enumerate(ids):
        check()
        if i == 16:
            start = time.perf_counter()
        h = m.model(mx.array([[tok]]), cache=cache)
        pair = h[0, 0, mx.array(m.words)]
        mx.eval(pair, [c.state for c in cache])
        logits.append(pair.tolist())
    return {"tps": (len(ids) - 16) / (time.perf_counter() - start), "logits": logits}


def extra(seed):
    check()
    meta = get("main-31-10.json")
    assert sha("main-31-10.npz") == meta["sha"]
    with np.load("main-31-10.npz") as f:
        a = f["keep"]
    slots = [128, 86, 56, 128, 86, 128][(seed - 31) % 6]
    m = Sized(slots)
    try:
        m.use(a)
        d = read()
        scores = {}
        for k in ("transfer", "guard"):
            scores[k] = m.full(d[k])
        n = sum(
            x == y
            for k, v in scores.items()
            for x, y in zip(v, meta["retained"][k]["scores"], strict=True)
        )
        out = {
            "pid": os.getpid(),
            "selected": meta["selected"],
            "slots": slots,
            "match": n,
            "scores": scores,
            "nonzero": bool(a.any()),
            "sha": meta["sha"],
        }
        ids = m.tok.encode(
            "林间的小路一直通向远处的村庄。河上有一座拱桥，桥边是新开的面包店。清早的行人停下来，听见小鸟从树梢飞过。"
            * 5,
            add_special_tokens=False,
        )[:112]
        out["tokens"] = ids
        out["measurements"] = []
        for name in "ABBA" if seed % 2 else "BAAB":
            m.use(a if name == "B" else ZERO)
            out["measurements"].append(dict(kind=name, **forced(m, ids)))
        out.update(time=stamp(), memory=usage())
        save(f"extra-{seed}.json", out)
    finally:
        m.close()


if __name__ == "__main__":
    import subprocess
    from pathlib import Path

    seed = int(sys.argv[1])
    check()
    if seed in (39, 40, 41) and not Path("prefill.json").exists():
        subprocess.run([sys.executable, "-Bu", "isolate.py"], check=True)
    if (
        seed in get("protection.json")["seeds"]
        and not Path(f"preserve-{seed}.json").exists()
    ):
        subprocess.run([sys.executable, "-Bu", "protect.py", str(seed)], check=True)
    check()
    if (
        seed <= 60
        and Path(f"eval4-{seed}.json").exists()
        and not Path(f"scale4-{seed}.json").exists()
    ):
        subprocess.run(
            [sys.executable, "-Bu", "compare.py", "scale4", str(seed)], check=True
        )
    if 40 <= seed <= 51 and not Path(f"schedule-{seed}.json").exists():
        check()
        if not Path(f"coverage-{seed}-00.json").exists():
            subprocess.run(
                [sys.executable, "-Bu", "learn.py", "coverage", str(seed), "0"],
                check=True,
            )
        subprocess.run([sys.executable, "-Bu", "curriculum.py", str(seed)], check=True)
    if seed >= 46:
        from common_night import log

        # Allow one subsequent retry, skipping all durable results.
        for job in (seed, seed - 1):
            if job < 46 or job > 61:
                continue
            if job != seed and not any(Path().glob(f"supplement_failure_{job}_*.json")):
                continue
            try:
                block, offset = divmod(job - 46, 4)
                order = (
                    get("decode_plan.json")["model_order"][block]
                    if offset == 0
                    else ["35"]
                )
                for size in order:
                    check()
                    if not Path(f"decode{size}-{job}.json").exists():
                        subprocess.run(
                            [sys.executable, "-Bu", "throughput.py", str(job), size],
                            check=True,
                        )
                if job <= 57 and not Path(f"ordercheck-{job}.json").exists():
                    check()
                    if not Path(f"matched-{job}-00.json").exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "learn.py",
                                "matched",
                                str(job),
                                "0",
                            ],
                            check=True,
                        )
                    subprocess.run(
                        [sys.executable, "-Bu", "ordercheck.py", str(job)], check=True
                    )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(f"supplement_failure_{job}_{time.time_ns()}.json", failure)
                log("supplement failed", failure)
    if 52 <= seed <= 64:
        for job in (seed - 13, seed - 14):
            if (
                job not in get("polarity_plan.json")["seeds"]
                or Path(f"cross35-{job}.json").exists()
            ):
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "transfer_test.py", str(job)], check=True
                )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(
                    f"supplement_failure_polarity_{job}_{time.time_ns()}.json", failure
                )
                log("polarity failed", failure)
    if 58 <= seed <= 70:
        for job in (seed - 19, seed - 20):
            if job not in get("online_plan.json")["seeds"]:
                continue
            try:
                for part in range(3):
                    check()
                    output = (
                        f"online-{job}-{part}.json"
                        if part < 2
                        else f"onlinecheck-{job}.json"
                    )
                    if not Path(output).exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "incremental.py",
                                str(job),
                                str(part),
                            ],
                            check=True,
                        )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(f"supplement_failure_online_{job}_{time.time_ns()}.json", failure)
                log("online failed", failure)
    if seed >= 62:
        from common_night import END

        start_drift = time.time()
        remaining = 2 if seed < 70 else 3
        if seed >= 77:
            remaining = 4
        for job, branch, part in get("drift_plan.json")["schedule"]:
            if (
                remaining <= 0
                or time.time() >= END - 1200
                or time.time() - start_drift > 260
            ):
                break
            if Path(f"drift-{job}-{branch}-{part:02}.json").exists():
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "drift.py", str(job), branch, str(part)],
                    check=True,
                )
                remaining -= 1
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(f"supplement_failure_drift_{job}_{time.time_ns()}.json", failure)
                log("drift failed", failure)
                break
    if seed >= 70 and time.time() < END - 2100:
        for job, slots in get("capacity_plan.json")["schedule"]:
            if Path(f"capacity-{job}-{slots}.json").exists():
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "capacity.py", str(job), str(slots)],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(
                    f"supplement_failure_capacity_{job}_{time.time_ns()}.json", failure
                )
                log("capacity failed", failure)
            break
    if seed >= 71 and time.time() < END - 1500:
        config = get("consolidate_plan.json")
        for job in config["seeds"]:
            if Path(f"consolidate-{job}.json").exists() or not all(
                Path(f"drift-{job}-{branch}-10.json").exists()
                for branch in config["branches"]
            ):
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "consolidate_online.py", str(job)],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(
                    f"supplement_failure_consolidate_{job}_{time.time_ns()}.json",
                    failure,
                )
                log("consolidation failed", failure)
            break
    if seed >= 76 and time.time() < END - 1500:
        for job in get("route_plan.json")["seeds"]:
            if (
                Path(f"route-{job}.json").exists()
                or not Path(f"drift-{job}-flip3-10.json").exists()
            ):
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "route_gate.py", str(job)],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(f"supplement_failure_route_{job}_{time.time_ns()}.json", failure)
                log("route failed", failure)
            break
    if seed >= 81 and time.time() < END - 1800:
        for job, slots in get("live_plan.json")["jobs"]:
            if (
                Path(f"live-{job}-{slots}.json").exists()
                or not Path(f"route-{job}.json").exists()
            ):
                continue
            if (
                len(list(Path().glob(f"supplement_failure_live_{job}_{slots}_*.json")))
                >= 2
            ):
                continue
            check()
            try:
                subprocess.run(
                    [sys.executable, "-Bu", "live_gate.py", str(job), str(slots)],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                check()
                failure = {
                    "seed": job,
                    "parent": seed,
                    "time": stamp(),
                    "command": exc.cmd[2:],
                    "code": exc.returncode,
                }
                save(
                    f"supplement_failure_live_{job}_{slots}_{time.time_ns()}.json",
                    failure,
                )
                log("live failed", failure)
            break
    extra(seed)
