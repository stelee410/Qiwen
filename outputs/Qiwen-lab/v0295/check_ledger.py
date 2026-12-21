from pathlib import Path
from fetch import test, resolve
from io292 import read
import asyncio

p = Path("ledger")
saved = read(p / "retrieved.json")
assert asyncio.run(test(p)) == saved
for row in saved["rows"]:
    assert resolve(row["query"], row["hits"] * 2) == row["expected"]
    assert (
        resolve(row["query"], [s for s in row["hits"] if not s.startswith("本地回执")])
        is None
    )
    if row["expected"] != row["original"]:
        assert (
            resolve(
                row["query"],
                [s for s in row["hits"] if "本地回执" not in s or "V2" not in s],
            )
            is None
        )
print("24 cold SQLite lookups, duplicate, missing and stale receipt checks matched.")
