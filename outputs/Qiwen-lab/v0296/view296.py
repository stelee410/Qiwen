"""Build a self-contained local replay. No model or network call at display time."""

import json
from pathlib import Path
from io292 import read

events = read("formal/events.json")
trace = read("formal/trace.json")
data = dict(
    s=read("formal/summary.json"),
    a=read("active/summary.json"),
    d=read("diagnostic/summary.json")["1.2"],
    e=events,
    t=trace,
    checks={k: read(f"active/{k}_trace.json") for k in read("active/summary.json")},
)
raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
    "<", r"\u003c"
)
template = Path("lab.html").read_text()
assert template.count("__DATA__") == 1
Path("index.html").write_text(template.replace("__DATA__", raw))
