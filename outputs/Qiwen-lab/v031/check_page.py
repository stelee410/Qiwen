"""Check the static page against the data files and local artifact links."""

from pathlib import Path
from html.parser import HTMLParser
from score import load
import sys

out = Path(sys.argv[1])


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            target = out / dict(attrs)["href"]
            assert target.is_file(), target


page = (out / "index.html").read_text()
Links().feed(page)
data = load(out / "summary.json")
long = load(out / "sustained.json")
for row in [*data["groups"].values(), data["rows"]["extra"], long["gpu"]]:
    assert f"{row['tps']:.2f}" in page
assert page.count("<details") == 14
assert (out / "tests.log").read_text().count("OK") >= 2
print("Static links, round data and output details verified.")
