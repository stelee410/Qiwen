from pathlib import Path
import json
from io292 import read

OLD = Path("../v0292")
SEEN = read(OLD / "language.json")
HIST = read(OLD / "unseen.json")
TUTOR = read("tutorial.json")
NEW = read("holdout.json")


def masked(t):
    return t.replace("{人}", "小林")


def listed(d, start=0, stop=None):
    return {masked(t): k for k, ts in d.items() for t in ts[start:stop]}


def inventory():
    packs = [
        listed(SEEN),
        listed(HIST),
        listed(TUTOR),
        *[listed(z) for z in NEW.values()],
    ]
    names = sorted(set().union(*packs))
    assert len(names) == sum(map(len, packs)) == 165
    return names


if __name__ == "__main__":
    print(json.dumps(inventory()))
