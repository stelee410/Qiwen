"""Cross-check RSS vs Darwin footprint in the separate 9B benchmark processes."""

import ctypes
import subprocess
import time

from common import cmd, q9, save


def find_server():
    p = subprocess.run(
        ["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False
    )
    for raw in p.stdout.splitlines():
        s = subprocess.run(
            ["ps", "-ww", "-p", raw, "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if s.startswith(cmd[0] + " --model " + str(q9) + " ") and "--cache-ram" in s:
            flags = s.split()
            return int(raw), {
                k: flags[flags.index(k) + 1] if k in flags else "auto"
                for k in ["--cache-ram", "--ctx-checkpoints", "--load-mode"]
            }
    return None, None


def run():
    call = ctypes.CDLL(None).proc_pid_rusage
    data = []
    misses = 0
    while misses < 45:
        pid, config = find_server()
        if not pid:
            time.sleep(0.25)
            misses += 1
            continue
        misses = 0
        r = {
            "flags": config,
            "start": time.time(),
            "samples": 0,
            "max_rss": 0.0,
            "max_footprint": 0.0,
        }
        buf = (ctypes.c_uint64 * 20)()
        while call(pid, 2, ctypes.byref(buf)) == 0:
            r["samples"] += 1
            r["max_rss"] = max(r["max_rss"], round(buf[8] / 2**20, 2))
            r["max_footprint"] = max(r["max_footprint"], round(buf[9] / 2**20, 2))
            time.sleep(0.01)
        r["end"] = time.time()
        data.append(r)
        print(r, flush=True)
        save("rss.json", data)


if __name__ == "__main__":
    run()
