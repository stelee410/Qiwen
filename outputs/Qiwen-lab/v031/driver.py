"""Fresh process per arm. Use the unmodified v0.30 forward loop."""

import json, sys, gc, ctypes, time, platform
from pathlib import Path
import engine
from engine import (
    mx,
    sha,
    usage,
    swap,
    MODEL,
    REV,
    GiB,
    version,
    load_tokenizer,
    load_model,
    Store,
)
from confirm import clean
from ahead import Stream, install
from native import Native

PACK = Path("../../../work/phase6/v031-io.bin")
EXTRA = [
    "给出一道适合初学者的几何证明题，详细证明，并说明两种常见误解。",
    "Write a technical memo on the tradeoffs of real-time audio processing on a battery powered device.",
    "用 Python 写一个能够对 CSV 数据分组、求和、排序的程序。包含边界条件和测试。",
]


def tasks(tok, suite):
    p = list(engine.prompts(tok, False))
    if suite == "legacy":
        yield from p[:3]
        return
    if suite == "extra":
        for i, t in enumerate(EXTRA):
            text = tok.apply_chat_template(
                [dict(role="user", content=t)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            yield f"extra{i}", tok.encode(text, add_special_tokens=False), 128, None
        return
    if suite == "smoke":
        yield p[1]
        return
    assert suite in ("full", "perf")
    yield "clean512", clean(tok), 128, None
    yield from p[1 : 3 if suite == "perf" else None]


def run(path, mode, suite):
    assert mode in ["resident", "sync", "gpu", "v030"] and not path.exists()
    folder = path.parent
    policy = json.loads((folder / "calibration.json").read_text())
    counts = json.loads((folder / "allocation.json").read_text())["8"]["counts"]
    assert len(counts) == 40 and sum(counts) == 3440 and min(counts) >= 64
    if mode in ["gpu", "sync"]:
        assert ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0) == 0
    mx.set_cache_limit(64 * 2**20)
    if mode != "resident":
        mx.set_wired_limit(8 * GiB)
    rec = dict(
        mode=mode,
        suite=suite,
        revision=REV,
        device=mx.device_info(),
        backend=str(mx.default_device()),
        os=platform.mac_ver()[0],
        versions={k: version(k) for k in ("mlx", "mlx-lm", "numpy", "transformers")},
        counts=counts,
        chunk=8,
        swap0=swap(),
        source={
            f: sha(f)
            for f in [
                "engine.py",
                "driver.py",
                "ahead.py",
                "ahead.c",
                "ahead.dylib",
                "arc100.json",
                "native.py",
                "pager.dylib",
                "../v030bench/confirm.py",
            ]
        },
        policy=sha(folder / "calibration.json"),
        runs=[],
    )
    start = time.perf_counter()
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    store = None
    try:
        if mode in ["gpu", "sync"]:
            store = Stream(PACK)
            install(model, store, counts, policy, mode == "gpu")
        elif mode == "v030":
            store = Store(1, path=PACK)
            for i, (layer, n) in enumerate(zip(model.layers, counts)):
                store.count = n
                layer.mlp.switch_mlp = Native(layer.mlp.switch_mlp, i, store)
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        rec.update(load=time.perf_counter() - start, loaded=usage())
        for task in tasks(tok, suite):
            r = engine.ask(model, tok, store, *task)
            rec["runs"].append(r)
            print(
                path.stem,
                r["name"],
                round(r["ttft"], 3),
                round(len(r["latency"]) / max(1e-9, sum(r["latency"])), 2),
                repr(r["text"][:8]),
                flush=True,
            )
        rec.update(swap1=swap(), final=usage())
        rec["peak"] = (
            max(rec["final"][k] for k in ["peak_rss", "peak_physical", "mlx_peak"])
            / GiB
        )
        print("peak", rec["peak"], flush=True)
        path.write_text(json.dumps(rec, ensure_ascii=False))
    finally:
        if store:
            store.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
