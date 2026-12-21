"""Budget test including model startup via Darwin lifetime physical footprint.
Two consecutive replays (one cold model, 30 foreground and 30 completed stages).
"""

import ctypes
import fcntl
import sys
import time
from pathlib import Path

from capacity import (
    launch,
    load_mode,
    model,
    q9,
    replay,
    run_stream,
    save,
    summarize,
    swap,
    verify,
)
from common import ROOT, digest, digest9


def lifetime(pid):
    buf = (ctypes.c_uint64 * 48)()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(buf)):
        raise OSError(pid)
    return round(buf[30] / 2**20, 2)


def test(m, label, rep):
    before = swap()
    with launch(m, label) as (p, log, pid):
        txt = log.read_text()
        assert "n_slots = 1, n_ctx_slot = 8192" in txt
        warm = lifetime(pid)
        run_stream(p, "直接写出数字 3。")
        t = time.perf_counter()
        e = replay(p, pid, rep)
        mid = lifetime(pid)
        e += replay(p, pid, rep + 3)
        duration = time.perf_counter() - t
        peak = lifetime(pid)
        assert peak >= max(x["mib"] for x in e)
        result = {
            "model": digest if m == model else digest9,
            "label": label,
            "rep": rep,
            "launch_peak": warm,
            "load_mode": load_mode(m),
            "first_peak": mid,
            "peak": peak,
            "seconds": duration,
            "swap_before": before,
            "swap_end": swap(),
            "summary": summarize(e),
            "events": e,
        }
        print(
            label,
            rep,
            warm,
            mid,
            peak,
            round(duration, 1),
            result["summary"],
            flush=True,
        )
        return result


if __name__ == "__main__":
    size = sys.argv[1]
    m = {"4": model, "9": q9}[size]
    verify(m)
    Path("long").mkdir(exist_ok=True)
    with (ROOT / "work/follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for rep in range(3):
            for label in ["small", "default"] if rep == 1 else ["default", "small"]:
                name = Path("long") / f"{size}-{label}-{rep}.json"
                if not name.exists():
                    save(name, test(m, label, rep))
