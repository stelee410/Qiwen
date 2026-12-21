"""Same-prompt local generation. Each invocation owns just one inference process."""

import os
import signal
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from bench import diff, make_prompt_cache, usage
from common import api, chat, encode, server
from local_runtime import read_memory
from plastic22 import ZERO
from stream_fit import cmd, model, verify

from common_night import check, get, log, save, sha, stamp
from compare import shutdown
from extra import Sized

PLAN = get("decode_plan.json")


def sequence(block):
    order = [0, 1, 2] if block % 2 == 0 else [2, 1, 0]
    arms = ["base", "trained"] if block in (0, 3) else ["trained", "base"]
    return [(arm, i) for arm in arms for i in order]


def four(block, meta):
    verify(model)
    path = Path(f"four-{PLAN['weights_seed']}.gguf").resolve()
    assert sha(path) == meta["digest"]
    flags = cmd + [
        "--load-mode",
        "none",
        "--reasoning-budget",
        "0",
        "--lora",
        str(path),
        "--lora-init-without-apply",
    ]
    with server(flags, {}, "/health") as (port, _, pid):

        def ask(text, n):
            check()
            prompt = chat(text)
            ids = encode(port, prompt)
            start = time.perf_counter()
            r = api(
                port,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": n,
                    "temperature": 0,
                    "seed": 73,
                    "cache_prompt": False,
                },
            )
            elapsed = time.perf_counter() - start
            t = r["timings"]
            return {
                "prompt_ids": ids,
                "seconds": elapsed,
                "count": t["predicted_n"],
                "tps": t["predicted_per_second"],
                "timings": t,
                "answer": r["content"],
            }

        warm = ask(PLAN["warmup"], PLAN["limits"]["warmup"])
        rows = []
        for arm, i in sequence(block):
            scale = int(arm == "trained")
            assert api(port, "/lora-adapters", [{"id": 0, "scale": scale}])["success"]
            assert api(port, "/lora-adapters")[0]["scale"] == scale
            row = ask(PLAN["questions"][i], PLAN["limits"]["tokens"])
            log("decode4", block, arm, i, row["count"], round(row["tps"], 2))
            rows.append(dict(arm=arm, question=i, **row))
        memory = read_memory(pid)
    return {
        "pid": pid,
        "peak_gib": memory[2] / 1024,
        "warmup": warm,
        "rows": rows,
        "server_mib": memory,
    }


def big(block, slots, meta):
    path = Path(f"pair35-{PLAN['weights_seed']}.npz")
    assert sha(path) == meta["digest"]
    with np.load(path) as z:
        weights = z["a"]
    m = Sized(slots)
    try:
        m.chunk = PLAN["limits"]["chunk"]
        for tap in (m.gate, m.norm, m.patch):
            tap.enabled = False

        def ask(text, n):
            check()
            ids = m.tok.encode(chat(text), add_special_tokens=False)
            cache = make_prompt_cache(m.model)

            def forward(tokens):
                logits = m.model(mx.array([tokens]), cache=cache)
                y = mx.argmax(logits[0, -1])
                mx.eval(y, [c.state for c in cache])
                return y.item()

            start_stats = m.store.stats()
            start = time.perf_counter()
            for j in range(0, len(ids), m.chunk):
                first = forward(ids[j : j + m.chunk])
            begin = time.perf_counter()
            pre = m.store.stats()
            output = [first]
            while len(output) < n and output[-1] not in m.tok.eos_token_ids:
                check()
                output.append(forward([output[-1]]))
            end = time.perf_counter()
            dec = diff(m.store.stats(), pre)
            assert dec["unique_requests"] == 320 * (len(output) - 1)
            return {
                "prompt_ids": ids,
                "seconds": end - start,
                "count": len(output),
                "tps": (len(output) - 1) / (end - begin),
                "first_s": begin - start,
                "answer": m.tok.decode(output),
                "ids": output,
                "prefill": diff(pre, start_stats),
                "decode": dec,
            }

        m.use(ZERO)
        warm = ask(PLAN["warmup"], PLAN["limits"]["warmup"])
        rows = []
        for arm, i in sequence(block):
            m.use(ZERO if arm == "base" else weights)
            row = ask(PLAN["questions"][i], PLAN["limits"]["tokens"])
            log("decode35", block, slots, arm, i, row["count"], round(row["tps"], 2))
            rows.append(dict(arm=arm, question=i, **row))
        mem = usage()
        return {
            "pid": os.getpid(),
            "peak_gib": mem["peak_physical"] / 2**30,
            "warmup": warm,
            "rows": rows,
            "memory": mem,
        }
    finally:
        m.close()


def run(seed, size):
    check()
    block, offset = divmod(seed - PLAN["start"], 4)
    slots = PLAN["slot_orders"][block][offset] if size == "35" else 0
    meta = get(f"fit{size}-{PLAN['weights_seed']}.json")
    data = four(block, meta) if size == "4" else big(block, slots, meta)
    save(
        f"decode{size}-{seed}.json",
        dict(
            seed=seed,
            block=block,
            slots=slots,
            digest=meta["digest"],
            protocol=sha("decode_plan.json"),
            time=stamp(),
            **data,
        ),
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    run(int(sys.argv[1]), sys.argv[2])
