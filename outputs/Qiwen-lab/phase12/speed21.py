"""Run in separate fresh processes, same slot budget, no journal or clock comparisons."""

import json
import sys
import time

from bench import usage

from channels import BENCH, teach
from compact21 import Compact
from samples21 import ROOT


def run(mode):
    if mode not in ("cold", "reuse"):
        raise ValueError("cold or reuse")
    model = Compact()
    if mode == "cold":
        model.fixed_prompt = None
    try:
        t = time.perf_counter()
        rows = []
        for examples in BENCH.values():
            for q in examples:
                start = time.perf_counter()
                entry = teach(model, q)
                if entry.get("tool") == "本机时钟":
                    entry.pop("output", None)
                rows.append({"entry": entry, "seconds": time.perf_counter() - start})
        output = {
            "elapsed": time.perf_counter() - t,
            "rows": rows,
            "reused": model.reused,
            "memory": usage(),
            "pager": model.store.stats(),
        }
        print(
            mode,
            output["elapsed"],
            model.reused,
            output["memory"]["peak_physical"] / 2**30,
        )
        (ROOT / f"route_{mode}.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2)
        )
    finally:
        model.close()


if __name__ == "__main__":
    run(sys.argv[1])
