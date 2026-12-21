import json
from pathlib import Path
from io292 import read

data = read("additional/details.json")
for d in data.values():
    d["trace"] = [
        {
            arm: [
                {"estimate": x["estimate"], "confidence": x["confidence"]}
                for x in ts[arm]
            ]
            for arm in ("before", "active")
        }
        for ts in d["trace"]
    ]
blob = json.dumps(
    dict(data=data, stats=read("additional/summary.json"), sweep=read("sweep.json")),
    ensure_ascii=False,
    separators=(",", ":"),
).replace("<", r"\u003c")
Path("index.html").write_text(Path("lab.html").read_text().replace("__DATA__", blob))
