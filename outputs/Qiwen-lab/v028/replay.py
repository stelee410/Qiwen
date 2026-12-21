"""Isolated C. A JSON list of questions in, no event records or answer key."""

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from backbone import extract, peak
from facts import answer
from plastic import predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("network", type=Path)
    p.add_argument("--text", help="单条线索，否则从标准输入读 JSON 字符串列表")
    args = p.parse_args()
    queries = [args.text] if args.text else json.load(sys.stdin)
    if (
        not isinstance(queries, list)
        or not 1 <= len(queries) <= 128
        or any(
            not isinstance(q, str) or not q.strip() or len(q) > 120 or "<|" in q
            for q in queries
        )
    ):
        p.error("需要 1 到 128 条纯文本，每条 1 到 120 字")
    with np.load(args.network, allow_pickle=False) as weights:
        pars = dict(weights)
    # Force a stable prompt boundary even when there is a single query.
    x, b, info = extract(queries + ["资料分拣。", "7 加 1 等于几？"])
    delta = predict(pars, x[:-2])
    rows = [
        answer(q, s, v, None) for q, s, v in zip(queries, b[:-2], delta, strict=True)
    ]
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "inputs": sorted(os.listdir(".")) if len(os.listdir(".")) < 3 else None,
                "weight": sha256(args.network.read_bytes()).hexdigest(),
                "peak": peak(),
                "info": info,
                "answers": rows,
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
