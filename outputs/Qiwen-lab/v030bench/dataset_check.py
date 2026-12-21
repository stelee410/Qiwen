import hashlib
import json
from pathlib import Path

import duckdb

for name, expected in {
    "arc.parquet": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "arc100.json": "18c49fd189c54486efafc617bcff900a8157c213a0cc5c25cda45a21e1a12e48",
}.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    print(name, expected)
data = json.loads(Path("arc100.json").read_text())["rows"]
rows = duckdb.sql("SELECT * FROM 'arc.parquet' LIMIT 100")
assert len(data) == 100
for i, (row, record) in enumerate(zip(rows.fetchall(), data, strict=True)):
    assert i == record["row_idx"]
    assert dict(zip(rows.columns, row, strict=True)) == record["row"], i
print("100 / 100 match the pinned parquet, including test positions 0–19.")
