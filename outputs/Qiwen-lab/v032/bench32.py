"""Single-session controlled trial. Never expose the answer or next token to a pager."""

import json, sys, os, ctypes, time, gc, platform
from pathlib import Path
import engine, driver, ahead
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
)
from bench import PROMPTS
from prepare import PACK
from pager import Store

NEW = [
    "一艘没有卫星定位的帆船怎样用地标、罗盘和海图定位？用一个具体数值例子详细推演两次方位观测和误差传播。",
    "Design a museum exhibit about the history of measuring time. Write the curatorial brief, visitor journey, and a detailed inventory of interactive exhibits.",
    "用 Python 实现一个带依赖关系的并行任务规划器，给出拓扑排序、环检测、关键路径计算、完整示例和单元测试。",
]


def chat(tok, text):
    return tok.encode(
        tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
        add_special_tokens=False,
    )


def tasks(tok, suite):
    if suite == "trial":
        for j, t in enumerate(NEW):
            yield f"new{j}", chat(tok, t), 160, None
        for j, t in enumerate(PROMPTS):
            yield f"long{j}", chat(tok, t), 512, None
    elif suite == "regress":
        yield from driver.tasks(tok, "full")
        yield from driver.tasks(tok, "extra")
        yield list(driver.tasks(tok, "legacy"))[0]
    elif suite == "pilot":
        yield (
            "pilot",
            chat(
                tok,
                "写一个用 Python 解析天气传感器 JSON 日志并输出逐日统计的工具，包含测试。",
            ),
            192,
            None,
        )
    else:
        raise ValueError(suite)


def system(mode, model, folder, pack):
    if mode == "resident":
        return None
    counts = json.loads((folder / "allocation.json").read_text())["8"]["counts"]
    policy = json.loads((folder / "calibration.json").read_text())
    if mode == "old":
        st = ahead.Stream(pack)
        ahead.install(model, st, counts, policy, True)
    else:
        import adaptive

        st = adaptive.Session(pack)
        adaptive.install(model, st, counts, policy, mode == "online")
    return st


def configure(mode):
    mx.set_cache_limit(64 * 2**20)
    if mode != "resident":
        if ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0):
            raise RuntimeError("QoS")
        mx.set_wired_limit(8 * GiB)


def run(path, mode, suite):
    assert not path.exists() and mode in ("resident", "online", "frozen", "old")
    configure(mode)
    out = path.parent
    files = [
        "bench32.py",
        "../v031/driver.py",
        "../v031/engine.py",
        "../v031/ahead.py",
        "../v031/ahead.c",
        "../v031/ahead.dylib",
        "../phase6/pager.py",
        "../phase6/bench.py",
        "arc100.json",
    ]
    if mode in ("online", "frozen"):
        files += ["adaptive.py", "adaptive.c", "adaptive.dylib"]
    rec = dict(
        mode=mode,
        suite=suite,
        revision=REV,
        device=mx.device_info(),
        backend=str(mx.default_device()),
        os=platform.mac_ver()[0],
        versions={k: version(k) for k in ("mlx", "mlx-lm", "numpy", "transformers")},
        chunk=8,
        swap0=swap(),
        source={f: sha(f) for f in files},
        policy=sha(out / "calibration.json"),
        allocation=sha(out / "allocation.json"),
        runs=[],
    )
    start = time.perf_counter()
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    st = system(mode, model, out, Path(os.environ["V32_PACK"]))
    try:
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        rec.update(load=time.perf_counter() - start, loaded=usage())
        for task in tasks(tok, suite):
            r = engine.ask(model, tok, st, *task)
            if hasattr(st, "snapshot"):
                r["learning"] = st.snapshot()
            rec["runs"].append(r)
            print(
                path.stem,
                r["name"],
                len(r["ids"]),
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
        if st:
            st.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
