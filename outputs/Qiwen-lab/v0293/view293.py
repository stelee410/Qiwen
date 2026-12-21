"""Render one self-contained local replay. Only the scorer supplies human labels."""

import json
from pathlib import Path
from inventory import listed
from simulation import groups
from io292 import read

data = read("followup/cases.json")
formal = read("formal/labels.json")
stats = read("followup/summary.json")
old = read("formal/summary.json")
labels = read("followup/labels.json")
sources = {**groups(), **{k: listed(v) for k, v in read("final_material.json").items()}}
for group, words in sources.items():
    for t, k in words.items():
        labels[t].update(group=group, truth=k)
for g, d in data.items():
    if g in old:
        stats[g]["legacy"] = old[g]["legacy"]
    for tr in d["trace"]:
        for stage in tr.values():
            for step in stage:
                del step["transition"]
    assert all(r["i"] == i // 6 for i, r in enumerate(d["rows"]))
lessons = read("followup/feedback.json")
payload = dict(
    worlds=read("counter.json")["worlds"],
    data=data,
    stats=stats,
    labels=labels,
    codes=formal["decoder"],
    minimal=formal["minimal"][-1],
    lessons=lessons,
    stories=read("example_result.json"),
)
text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
    "<", r"\u003c"
)
Path("index.html").write_text(Path("lab.html").read_text().replace("__DATA__", text))
