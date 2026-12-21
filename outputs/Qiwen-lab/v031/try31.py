"""One text request with the calibrated v0.31 GPU pager. For experimentation only."""

import argparse, ctypes, gc, json
from pathlib import Path
import engine
from driver import load_tokenizer, load_model, MODEL, mx, GiB
from prepare import PACK
from ahead import Stream, install


def ask(prompt, tokens, folder):
    tok = load_tokenizer(MODEL)
    rendered = tok.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(rendered, add_special_tokens=False)
    if not 1 <= tokens <= 512 or len(ids) > 512:
        raise ValueError(
            "当前实验限 512 个输入 token（含模板）及 1 至 512 个输出 token"
        )
    if mx.device_info()["max_recommended_working_set_size"] < 8 * GiB:
        raise RuntimeError("insufficient MLX memory headroom")
    if ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0):
        raise RuntimeError("thread QoS")
    mx.set_cache_limit(64 * 2**20)
    mx.set_wired_limit(8 * GiB)
    counts = json.loads((folder / "allocation.json").read_text())["8"]["counts"]
    assert sum(counts) == 3440 and len(counts) == 40 and min(counts) >= 64
    policy = json.loads((folder / "calibration.json").read_text())
    model, _ = load_model(MODEL, lazy=True)
    store = Stream(PACK)
    try:
        install(model, store, counts, policy, True)
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        return engine.ask(model, tok, store, "local", ids, tokens, None)
    finally:
        store.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--policy", type=Path, default=Path("run01"))
    args = p.parse_args()
    r = ask(args.prompt, args.tokens, args.policy)
    print(r["text"])
    peak = max(r["usage"][k] for k in ["peak_physical", "peak_rss", "mlx_peak"]) / GiB
    print(
        f"\n进程峰值 {peak:.2f} GiB，预取 {r['decode']['issued']}，命中 {r['decode']['useful']}。"
    )
