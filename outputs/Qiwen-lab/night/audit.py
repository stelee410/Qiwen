"""Final local read-only evidence check. No inference or new experiments."""

import json
import subprocess
import sys
import time
from pathlib import Path

from common_night import END, WORK, get, save, sha, stamp, write


def audit():
    status = get("status.json")
    failures = []
    records = [
        json.loads(line)
        for line in Path("ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    complete = {row["task"]: row for row in records if row["ok"]}
    for name, row in complete.items():
        if not Path(name).exists() or sha(name) != row["sha"]:
            failures.append(name)
    for p in Path().glob("*.npz"):
        meta = p.with_suffix(".json")
        if not meta.exists():
            if p.name.startswith("pair35-"):
                meta = Path(p.name.replace("pair35", "fit35")).with_suffix(".json")
            else:
                failures.append(p.name)
                continue
        if not meta.exists() or sha(p) != get(meta).get("sha", get(meta).get("digest")):
            failures.append(p.name)
    for p in Path().glob("four-*.gguf"):
        meta = Path(p.name.replace("four-", "fit4-")).with_suffix(".json")
        if not meta.is_file() or sha(p) != get(meta)["digest"]:
            failures.append(p.name)
    for j, digest in enumerate(get("signals.json")["hashes"]):
        p = WORK / f"signal{j:02}.npz"
        if not p.exists() or sha(p) != digest:
            failures.append(p.name)
    suite = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "test_phase11",
            "test_phase12",
            "test_phase13",
            "test_night",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    result = {
        "time": stamp(),
        "state": status["state"],
        "completed": len(complete),
        "unverified": failures,
        "tests": suite.returncode == 0,
        "log": suite.stdout + suite.stderr,
    }
    name = "audit" if status["state"] == "stopped" else "preflight"
    save(name + ".json", result)
    print(result, flush=True)
    if name == "audit":
        text = f"## 收尾复核\n\n{stamp()} · 已核对调度器完成的 {len(complete)} 项记录及现有快照。校验异常 {len(failures)} 项，测试{'通过' if result['tests'] else '未通过'}。详见 [复核记录](audit.json)。"
        write("audit.md", text)
        subprocess.run([sys.executable, "-B", "report.py"], timeout=30, check=True)


if __name__ == "__main__":
    if "--finish" in sys.argv:
        while time.time() < END - 175 and not (WORK / "STOP").exists():
            time.sleep(max(1, min(30, END - 175 - time.time())))
        while time.time() < END - 135 and get("status.json")["state"] != "stopped":
            time.sleep(2)
    audit()
