"""Single request at a time. Fresh KV per request, persistent expert slots."""

import argparse
import ctypes
import gc
import json
import os
import platform
import resource
import subprocess
from importlib import metadata
from pathlib import Path
from time import perf_counter as now

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model, load_tokenizer

from pager import Store, install
from prepare import LAYERS, MODEL, REV, STRIDE

PROMPTS = [
    "请用中文分五点解释，为什么端侧大模型的激活参数少，实际内存占用仍可能很高？",
    "用 Python 实现一个固定容量的最近最少使用缓存，并给出带断言的使用示例。",
]
LIB = ctypes.CDLL(None)
GiB = 2**30


def usage():
    b = (ctypes.c_uint64 * 48)()
    if LIB.proc_pid_rusage(os.getpid(), 4, ctypes.byref(b)):
        raise OSError("proc_pid_rusage")
    return {
        "rss": b[8],
        "physical": b[9],
        "peak_physical": b[30],
        "disk_read": b[18],
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mlx_peak": mx.get_peak_memory(),
        "mlx_active": mx.get_active_memory(),
    }


def swap():
    return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()


def stats(store):
    return dict(**(store.stats() if store else {}), disk_read=usage()["disk_read"])


def diff(after, before):
    return {k: v - before[k] for k, v in after.items()}


def generate(model, tok, store, question, args):
    template = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = tok.encode(template, add_special_tokens=False)
    cache = make_prompt_cache(model)

    def forward(ids):
        scores = model(mx.array([ids]), cache=cache)
        best = mx.argmax(scores[:, -1, :], axis=-1)
        mx.eval(best, [c.state for c in cache])
        return best.item()

    initial = stats(store)
    start = now()
    for i in range(0, len(prompt), args.chunk):
        first = forward(prompt[i : i + args.chunk])
    ttft = now() - start
    after_prompt = stats(store)
    ids = [first]
    delays = []
    stop = tok.eos_token_ids | {248044, 248046}
    while len(ids) < args.tokens and ids[-1] not in stop:
        t = now()
        ids.append(forward([ids[-1]]))
        delays.append(now() - t)
    total = sum(delays)
    dec = diff(stats(store), after_prompt)
    if store:
        if dec["unique_requests"] != 320 * len(delays):
            raise AssertionError(dec)
        dec.update(
            hit_rate=1 - dec["misses"] / max(1, dec["unique_requests"]),
            occupied_slots=sum(len(l.mlp.switch_mlp.slots.lru) for l in model.layers),
        )
    return {
        "question": question,
        "prompt_tokens": len(prompt),
        "ids": ids,
        "answer": tok.decode(ids),
        "ttft_s": ttft,
        "decode_tokens": len(delays),
        "decode_s": total,
        "decode_tps": len(delays) / total if total else 0,
        "prefill": diff(after_prompt, initial),
        "decode": dec,
        "latency_ms": [round(d * 1000, 3) for d in delays],
        "usage": usage(),
    }


class HostRoute:
    """Control for synchronizing every router without moving any weights."""

    def __init__(self, switch):
        self.switch = switch

    def __call__(self, x, indices):
        ids = np.asarray(indices).reshape(-1).tolist()
        local = mx.array(ids, dtype=indices.dtype).reshape(indices.shape)
        return self.switch(x, local)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, choices=[0, 4, 6, 8, 12, 16], default=0)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--order", choices=["A", "AA", "AB", "ABA"], default="ABA")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--sync-router", action="store_true")
    args = parser.parse_args()
    if args.sync_router and (args.slots or args.budget):
        parser.error("sync control is resident only")
    n = args.slots or {0: 0, 4: 26, 6: 56, 8: 86, 12: 146, 16: 206}[args.budget]
    if not (1 <= args.tokens and 1 <= args.chunk and (not n or args.chunk * 8 <= n)):
        parser.error("bad dimensions")
    if not Path("weights.json").exists() or any(MODEL.glob("*.aria2")):
        parser.error("run prepare.py first")
    mx.set_cache_limit(64 * 2**20)
    result = {
        "revision": REV,
        "sync_router": args.sync_router,
        "device": mx.device_info(),
        "macos": platform.mac_ver()[0],
        "versions": {
            k: metadata.version(k) for k in ["mlx", "mlx-lm", "numpy", "transformers"]
        },
        "budget_gib": args.budget,
        "slots": n,
        "pool_bytes": n * STRIDE * LAYERS,
        "nocache": bool(n and not args.cached),
        "chunk": args.chunk,
        "tokens": args.tokens,
        "swap_before": swap(),
        "runs": [],
    }
    start = now()
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    store = None
    try:
        if n:
            store = Store(n, nocache=not args.cached)
            install(model, store)
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        if args.sync_router:
            for layer in model.layers:
                layer.mlp.switch_mlp = HostRoute(layer.mlp.switch_mlp)
        result.update(load_s=now() - start, loaded=usage())
        print(args.out, result["loaded"], flush=True)
        for key in args.order:
            rec = generate(model, tok, store, PROMPTS[ord(key) - 65], args)
            rec["task"] = key
            result["runs"].append(rec)
            print(
                key,
                round(rec["ttft_s"], 2),
                round(rec["decode_tps"], 2),
                rec["decode"],
                rec["answer"][:36],
                flush=True,
            )
        result.update(final=usage(), swap_after=swap())
        peak = max(
            result["final"][k] for k in ["peak_rss", "peak_physical", "mlx_peak"]
        )
        result["peak_gib"] = peak / GiB
        result["within_target"] = peak <= args.budget * GiB if args.budget else None
        print("peak", result["peak_gib"], flush=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    finally:
        if store:
            store.close()


if __name__ == "__main__":
    main()
