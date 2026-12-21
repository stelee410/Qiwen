"""Synthetic annotation, deliberately separate from inference."""

from tasks19 import rows


def target(bits, teacher="default"):
    a, b, c = bits
    if teacher == "default":
        return int(a and not c)
    if teacher == "swapped":
        return int(b and not c)
    if teacher == "reverse":
        return 1 - int(a and not c)
    raise ValueError(teacher)


class Oracle:
    def __init__(self, teacher="default"):
        self.source = [
            r for r in rows() if r["split"] == "pool" and r["task"] == "remind"
        ]
        self.seen = set()
        self.teacher = teacher

    def answer(self, i):
        if i not in range(len(self.source)) or i in self.seen:
            raise ValueError("held out or duplicate")
        self.seen.add(i)
        return target(self.source[i]["bits"], self.teacher)
