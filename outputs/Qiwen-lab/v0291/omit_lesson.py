"""Post-hoc control on transfer alone. No access to the final evaluation."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from education import fit, update
from experiment import summarize
from measure import read, write


def run():
    lessons = Path("lessons.txt").read_text().splitlines()
    rows = read("transfer/rows.json")
    subjects = Path("transfer.txt").read_text().splitlines()
    assert len(lessons) == len(subjects) == 12 and len(rows) == 96
    weights = [fit()]
    with TemporaryDirectory() as tmp, chdir(tmp):
        for i in range(12):
            Path("lessons.txt").write_text("\n".join(lessons[:i] + lessons[i + 1 :]))
            weights.append(fit())
    # Each network predicts on ALL examples. Only the scoring step groups by construction.
    trials = [[update(row, w) for row in rows] for w in weights]
    assert (
        summarize(trials[0], "educated", False)
        == read("transfer/education.json")["transfer"]["educated"]
    )
    for i, line in enumerate(subjects):
        assert rows[8 * i]["query"] == line.split("|")[3] + "。"
    results = {}
    for name, offset in [("complete", None), ("omit_same", 0), ("omit_next", 1)]:
        part = [
            trials[0 if offset is None else 1 + (i // 8 + offset) % 12][i]
            for i in range(96)
        ]
        report = summarize(part, "educated", False)
        report["active"] = sum(int(x["active"]) for x in part)
        results[name] = report
    return results


if __name__ == "__main__":
    write("omit_lesson.json", run())
