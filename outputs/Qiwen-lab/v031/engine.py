from pathlib import Path
from time import perf_counter
import gc, json, platform, sys, hashlib
from importlib.metadata import version
import numpy as np
import mlx.core as mx
from bench import (
    usage,
    stats,
    diff,
    swap,
    GiB,
    MODEL,
    REV,
    STRIDE,
    LAYERS,
    Store,
    load_model,
    load_tokenizer,
    make_prompt_cache,
)
from pager import Paged


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prompts(tok, perf):
    def chat(t):
        s = tok.apply_chat_template(
            [{"role": "user", "content": t}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok.encode(s, add_special_tokens=False)

    head = chat("请阅读这份虚构仓储记录，按编号逐行复述，并解释每笔记录。\n")
    padding = tok.encode(
        "".join(
            f"记录{i:03}号，蓝色物品入库三件，红色物品出库两件。\n" for i in range(50)
        ),
        add_special_tokens=False,
    )
    # Keep the exact chat suffix and trim only the filler.
    fixed = head[:-12] + padding[: 512 - len(head)] + head[-12:]
    assert len(fixed) == 512
    yield "pp512", fixed, 128, None
    yield (
        "code",
        chat(
            "Implement a binary search tree with insertion, lookup and in-order traversal in Python. Include unit tests for edge cases."
        ),
        128,
        None,
    )
    yield (
        "zh",
        chat(
            "请分八节详细描述一座图书馆从选址、设计到对公众开放的过程，每节至少写三句话。"
        ),
        128,
        None,
    )
    if perf:
        return
    for record in json.loads(Path("arc100.json").read_text())["rows"][:20]:
        r = record["row"]
        choices = r["choices"]
        options = "\n".join(
            f"{k}. {s}" for k, s in zip(choices["label"], choices["text"], strict=True)
        )
        text = "Answer with the option label only.\n" + r["question"] + "\n" + options
        yield r["id"], chat(text), 1, r["answerKey"]


def ask(model, tok, store, name, prompt, limit, answer):
    cache = make_prompt_cache(model)

    def forward(ids):
        scores = model(mx.array([ids]), cache=cache)
        best = mx.argmax(scores[:, -1, :], axis=-1)
        mx.eval(best, [c.state for c in cache])
        return best.item()

    if store: store.decoding = False
    before = stats(store)
    t = perf_counter()
    for i in range(0, len(prompt), 8):
        first = forward(prompt[i : i + 8])
    ttft = perf_counter() - t
    middle = stats(store)
    if store: store.decoding = True
    out = [first]
    times = []
    stop = tok.eos_token_ids | {248044, 248046}
    while len(out) < limit and out[-1] not in stop:
        t = perf_counter()
        out.append(forward([out[-1]]))
        times.append(perf_counter() - t)
    after = stats(store)
    dec = diff(after, middle)
    if store:
        assert dec["unique_requests"] == 320 * len(times)
    return dict(
        name=name,
        prompt=prompt,
        ids=out,
        text=tok.decode(out),
        expected=answer,
        ttft=ttft,
        latency=times,
        prefill=diff(middle, before),
        decode=dec,
        usage=usage(),
    )


def run(path, mode, budget, perf):
    assert not path.exists()
    assert (budget == 0) == (mode == "resident")
    assert mode in ("resident", "uniform", "layer", "native", "native_uniform")
    assert budget in (0, 8, 12)
    counts = [{0: 0, 8: 86, 12: 146}[budget]] * LAYERS
    if mode in ("layer", "native"):
        c = json.loads((path.parent / "allocation.json").read_text())[str(budget)][
            "counts"
        ]
        assert (
            len(c) == LAYERS
            and sum(c) == sum(counts)
            and min(c) >= 64
            and max(c) <= 256
        )
        counts = c
    mx.set_cache_limit(64 * 2**20)
    rec = dict(
        mode=mode,
        budget=budget,
        counts=counts,
        perf=perf,
        chunk=8,
        revision=REV,
        device=mx.device_info(),
        backend=str(mx.default_device()),
        os=platform.mac_ver()[0],
        versions={k: version(k) for k in ("mlx", "mlx-lm", "numpy", "transformers")},
        engine=sha("engine.py"),
        data=sha("arc100.json"),
        swap0=swap(),
        runs=[],
    )
    start = perf_counter()
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    store = None
    try:
        if budget:
            cls = Paged
            if mode.startswith("native"):
                from native import Native

                cls = Native
                rec["native"] = [
                    sha(f) for f in ("native.py", "pager.c", "pager.dylib")
                ]
            store = Store(counts[0])
            assert len(model.layers) == len(counts)
            for i, (layer, n) in enumerate(zip(model.layers, counts, strict=True)):
                store.count = n
                assert layer.mlp.num_experts == 256 and layer.mlp.top_k == 8
                layer.mlp.switch_mlp = cls(layer.mlp.switch_mlp, i, store)
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        rec.update(load=perf_counter() - start, loaded=usage())
        print(path, "load", round(rec["load"], 2), flush=True)
        for args in prompts(tok, perf):
            r = ask(model, tok, store, *args)
            rec["runs"].append(r)
            print(
                r["name"],
                len(r["prompt"]),
                len(r["ids"]),
                round(r["ttft"], 3),
                round(len(r["latency"]) / max(sum(r["latency"]), 1e-9), 2),
                repr(r["text"][:10]),
                flush=True,
            )
        rec.update(final=usage(), swap1=swap())
        rec["peak"] = (
            max(rec["final"][k] for k in ("peak_physical", "peak_rss", "mlx_peak"))
            / GiB
        )
        print("peak", rec["peak"], flush=True)
        path.write_text(json.dumps(rec, ensure_ascii=False))
    finally:
        if store:
            store.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), "--perf" in sys.argv)
