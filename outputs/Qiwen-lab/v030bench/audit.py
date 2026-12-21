"""Independently regenerate inputs and re-decode outputs with the pinned tokenizer."""

import sys
from pathlib import Path
from engine import prompts, MODEL, load_tokenizer
from report import load, check, ARMS

folder = Path(sys.argv[1])
tok = load_tokenizer(MODEL)
inputs = list(prompts(tok, False))
names = (folder / "order.txt").read_text().split()
check(
    len(names) == len(set(names))
    and set(names)
    == set(ARMS) | {"uniform2", "layer2", "native2", "staged2", "wired2", "native12r"},
    "run order",
)
for label in names:
    d = load(folder / (label + ".json"))
    rows = d["runs"]
    for row, (name, prompt, limit, answer) in zip(
        rows, inputs[:3] if d["perf"] else inputs, strict=True
    ):
        check(
            (row["name"], row["prompt"], len(row["ids"]), row["expected"])
            == (name, prompt, limit, answer),
            label,
        )
        check(tok.decode(row["ids"]) == row["text"], "decode " + label)
    print(label, len(rows), "inputs and decoded answers verified")
print("pp512 start:", repr(tok.decode(inputs[0][1][:45])))
print("pp512 end:", repr(tok.decode(inputs[0][1][-36:])))
