"""Check that the static view agrees with raw results and all files are local."""

from html.parser import HTMLParser
from pathlib import Path
from score import load, check
import sys

out = Path(sys.argv[1])


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            f = out / dict(attrs)["href"]
            check(f.is_file(), str(f))


page = (out / "index.html").read_text()
Links().feed(page)
s = load(out / "summary.json")
for arm in s["groups"].values():
    for row in arm.values():
        for value in [row["tps"], *row["rounds"]]:
            check(f"{value:.2f}" in page, "speed missing")
for i in (1, 2):
    for t in s["rows"][f"live{i}"]["tasks"]:
        for v in t["blocks"]:
            check(f">{v:.2f}</span>" in page, "window")
check(
    page.count("<details>") == (10 if (out / "fresh2.json").exists() else 5)
    and page.count("</span>") >= s["windows"],
    "outputs",
)
check((out / "tests.log").read_text().count("\nOK") == 2, "unit tests")
if (out / "extra.json").exists():
    e = load(out / "extra.json")
    for a in e["groups"].values():
        for group in a.values():
            for v in [*group["rounds"], group["tps"]]:
                check(f"{v:.2f}" in page, "supplemental speed")
    for i in [1, 2]:
        for t in e["rows"][f"fresh{i}"]["tasks"]:
            for v in t["blocks"]:
                check(f">{v:.2f}</span>" in page, "fresh window")
print("Local links, outputs, speeds and windows verified.")
