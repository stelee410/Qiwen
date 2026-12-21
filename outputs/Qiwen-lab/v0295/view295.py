"""Build the offline replay from measured runs, including intermediate predictions."""
import json
from pathlib import Path

from environment import DEC, Design, read
from protection import adapt, projector
from sleep import curriculum, lesson


def build():
    d = Design()
    seed = 29500
    ready = lesson(d, "sleep", seed)[0]["ready"]
    shield = adapt(d, ready, curriculum(d, seed)[-1], projector(d))
    exam = read("formal/exam.json")
    for key, w in (("ready", ready), ("shield", shield)):
        guesses = d.decisions(w)[2]
        for r in exam:
            r[key] = DEC[guesses[d.by[r["text"]]]]
    data = dict(
        scores=read("formal/summary.json"),
        pairs=read("formal/pairs.json"),
        exam=exam,
        report=read("formal/report.json"),
        diag=read("diagnostic/results.json")["summary"],
        codes=DEC,
        blocks=read("formal/sleep_log.json")["blocks"],
        records=read("formal/records.json"),
        receipts=read("ledger/retrieved.json")["rows"],
        evidence=read("ledger/education.json"),
    )
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    html = Path("lab.html").read_text()
    assert html.count("__DATA__") == 1
    Path("index.html").write_text(html.replace("__DATA__", encoded.replace("<", r"\u003c")))


if __name__ == "__main__":
    build()
