"""Apple Silicon residency experiment, scoped to one MLX process."""

from engine import mx, run, sha, Path, sys, json, GiB

if __name__ == "__main__":
    path = Path(sys.argv[1])
    budget = 8
    if mx.device_info()["max_recommended_working_set_size"] < 2 * budget * GiB:
        raise RuntimeError("insufficient headroom for the optional wiring experiment")
    old = mx.set_wired_limit(budget * GiB)
    print("previous wired limit", old, flush=True)
    try:
        run(path, "native", budget, "--perf" in sys.argv)
    finally:
        mx.synchronize()
        limit = mx.set_wired_limit(old)
    d = json.loads(path.read_text())
    d.update(wired_limit=limit, wrapper=sha(__file__))
    path.write_text(json.dumps(d, ensure_ascii=False))
