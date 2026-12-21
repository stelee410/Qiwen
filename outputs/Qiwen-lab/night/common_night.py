import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2] / "work/night"
WORK.mkdir(parents=True, exist_ok=True)
TZ = ZoneInfo("Asia/Singapore")
END = datetime(2026, 12, 14, 8, tzinfo=TZ).timestamp()


def stamp():
    return datetime.now(TZ).isoformat(timespec="seconds")


def check():
    if time.time() >= END or (WORK / "STOP").exists():
        raise SystemExit(75)


def write(path, text):
    p = Path(path)
    tmp = p.with_suffix("." + str(os.getpid()) + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def save(path, data):
    write(path, json.dumps(data, ensure_ascii=False, allow_nan=False))


def get(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def npwrite(path, **args):
    import numpy as np

    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **args)
    temp.replace(path)


def log(*args):
    print(stamp(), *args, flush=True)
