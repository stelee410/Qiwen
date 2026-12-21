"""Bounded supervisor. Never more than one inference child. Stop even if a trial hangs."""

import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from common_night import END, WORK, check, get, log, save, sha, stamp

HI = END - 180
lock = (WORK / "pilot.lock").open("a")


def tasks(seed):
    if seed == 31:
        yield "signals.json", ["stream.py"]
        for j in range(11):
            yield f"main-31-{j:02}.json", ["learn.py", "main", "31", str(j)]
    for arm in ["fit4", "fit35", "eval4", "eval35"]:
        yield f"{arm}-{seed}.json", ["compare.py", arm, str(seed)]
    for mode in [
        "mix",
        "recent",
        "balanced",
        "sparse",
        "active",
        "randomorder",
        "noise",
        "reverse",
    ]:
        if (mode in ("recent", "reverse") and seed != 31) or (
            mode == "balanced" and seed == 31
        ):
            continue
        yield f"{mode}-{seed}-00.json", ["learn.py", mode, str(seed), "0"]
    if Path("extra.py").exists():
        yield f"extra-{seed}.json", ["extra.py", str(seed)]


def status(state, task=None, pid=None):
    save(
        "status.json",
        {
            "time": stamp(),
            "state": state,
            "task": task,
            "child": pid,
            "pid": os.getpid(),
            "cutoff": END,
        },
    )
    if Path("report.py").exists():
        try:
            subprocess.run([sys.executable, "-B", "report.py"], timeout=15, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            log("report", str(exc))


def halted():
    return time.time() >= HI or (WORK / "STOP").exists()


def stop(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def run(task, args):
    if shutil.disk_usage(WORK).free < 5 * 2**30:
        raise OSError("low disk space")
    log("start", task)
    with (WORK / (task + ".log")).open("ab") as f:
        proc = subprocess.Popen(
            [sys.executable, "-Bu", *args],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        then = time.time()
        try:
            status("running", task, proc.pid)
            while proc.poll() is None:
                if halted() or time.time() - then > 1000:
                    break
                time.sleep(1)
        finally:
            stop(proc)
    ok = proc.returncode == 0 and Path(task).is_file()
    row = {
        "time": stamp(),
        "task": task,
        "seconds": round(time.time() - then, 2),
        "ok": ok,
        "code": proc.returncode,
        "pid": proc.pid,
    }
    if ok:
        row["sha"] = sha(task)
    with open("ledger.jsonl", "a") as out:
        import json

        print(json.dumps(row), file=out)
    log("done", row)
    return ok


def runplan():
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("pilot already running")
        return
    check()
    (WORK / "pilot.pid").write_text(str(os.getpid()))
    # The initial main sequence may have been started interactively.
    while (
        subprocess.run(
            ["pgrep", "-f", "^bash begin[.]sh$"], check=False, capture_output=True
        ).returncode
        == 0
    ):
        if halted():
            return
        time.sleep(3)
    failures = {}
    try:
        seed = 31
        while not halted():
            for task, args in tasks(seed):
                if halted() or time.time() > HI - 100:
                    break
                if Path(task).exists():
                    get(task)
                    continue
                if (
                    args[0] == "compare.py"
                    and args[1].startswith("eval")
                    and not Path(task.replace("eval", "fit")).exists()
                ):
                    continue
                family = "-".join(task.split("-")[:1])
                if failures.get(family, 0) >= 3:
                    continue
                for attempt in range(2):
                    if halted():
                        break
                    if run(task, args):
                        failures[family] = 0
                        break
                    failures[family] = failures.get(family, 0) + 1
                    log("failed", task, attempt)
                    time.sleep(3)
            status("review", f"cycle {seed}")
            seed += 1
            if time.time() > HI - 100:
                break
            if seed > 130:
                break
        while not halted():
            time.sleep(2)
    finally:
        status("stopped")


if __name__ == "__main__":
    runplan()
