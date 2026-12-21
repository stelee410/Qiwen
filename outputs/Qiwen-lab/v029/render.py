import json
from pathlib import Path

from learn import grade
from measure import read

rows, summary = grade(Path("learned"))
assert json.loads(json.dumps(rows)) == read("learned/rows.json")
assert summary == read("learned/summary.json")
s = Path("lab.html").read_text()
for token, obj in [("__DATA__", rows), ("__SUMMARY__", summary)]:
    s = s.replace(
        token,
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
Path("index.html").write_text(s)
