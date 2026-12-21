"""Generate an offline HTML lab report. No raw chat data, remote resources or services."""

import json
from pathlib import Path

from audit import main, read

main()
summary = read("summary.json")
for row in summary["long"]:
    runs = [read(f"long/{row['size']}-{row['kind']}-{i}.json") for i in range(3)]
    row["stages"] = [
        max(r[k] for r in runs) for k in ("launch_peak", "first_peak", "peak")
    ]
for name in ["transfer", "fresh"]:
    if Path(name + ".json").exists():
        summary[name + "Raw"] = read(name + ".json")
if Path("tools.json").exists():
    summary["toolRaw"] = read("tools.json")
    if Path("native-test.json").exists():
        summary["toolRaw"]["results"].update(read("native-test.json")["results"])
if Path("soak.json").exists():
    summary["series"] = read("soak.json")
html = (
    Path(__file__)
    .with_name("view.in")
    .read_text()
    .replace(
        "/*RESULTS*/",
        json.dumps(summary, ensure_ascii=False, separators=(",", ":")).replace(
            "</", "<\\/"
        ),
    )
)
Path("实验对照.html").write_text(html)
