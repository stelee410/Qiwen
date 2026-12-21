"""Post-hoc failure analysis. Identity comes from the issuing simulator, not a new phrasing."""

from plastic import Memory
from experiment import base, lessons, train, next_end, diagnostic, write, effect
import re


def observe(m, light, code, receipt, observed):
    if not re.fullmatch(r"TK[0-9]{6}", receipt):
        raise ValueError("A verified receipt number is required")
    # The caller must authenticate the receipt and deduplicate reissued identifiers.
    m.learn(light, code, receipt, observed)


def audit():
    v, model = base()
    pairs = lessons(v, model)
    result = {}
    for mode in ["one_receipt_many_phrasings", "many_receipts_one_phrasing"]:
        runs = {}
        for key in ["phrase", "receipt"]:
            m = next_end(train(pairs, "distinct"))
            if key == "receipt":
                m = Memory()
                for i in range(8):
                    for j in [0, 1]:
                        for pos, k in enumerate("ABCDE"):
                            code, _, y = pairs[k, i, effect(j, k)]
                            observe(
                                m, j, code, f"TK{100000 + 100 * i + 10 * j + pos}", y
                            )
            assert diagnostic(m)["full"] == 10
            curve = []
            for i in range(8):
                for pos, k in enumerate("BC"):
                    dup = mode.startswith("one_receipt")
                    ix = (8 + i) % 15 if dup else 8
                    code, t, y = pairs[k, ix, k]
                    if key == "receipt":
                        observe(
                            m, 1, code, f"TK{200000 + 10 * (0 if dup else i) + pos}", y
                        )
                    else:
                        m.learn(1, code, t, y)
                curve.append(
                    diagnostic(m)["changed"] if dup else 2 - diagnostic(m)["changed"]
                )
            runs[key] = curve
        result[mode] = runs
    return result


if __name__ == "__main__":
    result = audit()
    print(result)
    write("provenance.json", result)
