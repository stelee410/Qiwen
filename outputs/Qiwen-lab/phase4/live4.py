"""Reuse the previous HTTP workload, same task count and duration limits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase3"))
from live import run

if __name__ == "__main__":
    run("local4", "live4.json")
