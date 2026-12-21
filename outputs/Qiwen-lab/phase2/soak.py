"""Half-hour residency check. Skip replay while other device benchmarks hold the lock. Include idle time."""

import fcntl
import time

from capacity import footprint, launch, model, replay, save, summarize, swap, verify
from common import ROOT


def run():
    verify(model)
    log = ROOT / "work/follow"
    with (
        launch(model, "mid") as (port, _, pid),
        (log / "device.lock").open("a") as lock,
    ):
        rows = []
        start = time.monotonic()
        while True:
            now = time.monotonic() - start
            row = {"seconds": round(now, 1), "mib": footprint(pid), "swap": swap()}
            if now >= 1800:
                rows.append(row)
                save("soak.json", rows)
                break
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if len(rows) % 2 == 0:
                    events = replay(port, pid, 100 + len(rows))
                    row.update(summary=summarize(events), end=footprint(pid))
            except BlockingIOError:
                row["held_for_benchmark"] = True
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            rows.append(row)
            save("soak.json", rows)
            print(len(rows), row, flush=True)
            time.sleep(max(0, len(rows) * 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    run()
