from pathlib import Path
import os, json, sys, time, gc, platform
import bench32 as b, engine, overlap, adaptive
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
from tasks33 import tasks


def setup(mode, model, out, pack):
    if mode == "resident":
        return None
    counts = json.loads((out / "allocation.json").read_text())["8"]["counts"]
    policy = json.loads((out / "calibration.json").read_text())
    if mode == "old":
        st = adaptive.Session(pack)
        overlap.pipeline(model, st, counts, policy, True)
    else:
        import schedule

        st = schedule.install(model, pack, counts, policy, mode)
    return st


def run(path, mode, suite):
    assert not path.exists() and mode in (
        "resident",
        "old",
        "reward",
        "locked",
        "fixed",
    )
    b.configure(mode)
    out = path.parent
    files = [
        "bench33.py",
        "tasks33.py",
        "../v032/bench32.py",
        "../v032/overlap.py",
        "../v032/adaptive.py",
        "../v032/adaptive.c",
        "../v031/engine.py",
        "../phase6/pager.py",
        "arc100.json",
    ]
    if mode not in ("resident", "old"):
        files += ["schedule.py", "reward.c"]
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
    if mode != "resident":
        rec["library"] = sha(
            "../v032/adaptive.dylib" if mode == "old" else "reward.dylib"
        )
    start = time.perf_counter()
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    st = setup(mode, model, out, Path(os.environ["V33_PACK"]))
    try:
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        rec.update(load=time.perf_counter() - start, loaded=usage())
        for task in tasks(tok, suite):
            r = engine.ask(model, tok, st, *task)
            if st:
                r["learning"] = st.snapshot()
            rec["runs"].append(r)
            print(
                path.stem,
                r["name"],
                len(r["ids"]),
                round(r["ttft"], 3),
                round(len(r["latency"]) / max(1e-9, sum(r["latency"])), 2),
                round(usage()["peak_physical"] / GiB, 3),
                flush=True,
            )
            if suite == "long" and len(r["ids"]) != task[2]:
                raise ValueError("early EOS")
        rec.update(swap1=swap(), final=usage())
        rec["peak"] = (
            max(rec["final"][k] for k in ("peak_rss", "peak_physical", "mlx_peak"))
            / GiB
        )
        print("peak", rec["peak"], flush=True)
        path.write_text(json.dumps(rec, ensure_ascii=False))
    finally:
        if st:
            st.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
