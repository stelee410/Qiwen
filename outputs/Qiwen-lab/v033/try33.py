"""One local session. Independent KV, shared scheduler across questions."""

import argparse, gc
from pathlib import Path
from prepare import PACK
from bench33 import setup, b, MODEL, mx, load_model, load_tokenizer, engine


def questions():
    print("每题重建上下文，保留调度状态。输入 /quit 清空并退出。")
    while True:
        try:
            line = input("› ")
        except EOFError:
            return
        if line.strip() == "/quit":
            return
        yield line


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompts", nargs="*")
    p.add_argument("--tokens", default=256, type=int)
    p.add_argument(
        "--mode", choices=["reward", "fixed", "locked", "old"], default="reward"
    )
    opts = p.parse_args()
    if not 1 <= opts.tokens <= 4096:
        p.error("输出长度应在 1 到 4096 之间")
    if mx.device_info()["max_recommended_working_set_size"] < 8 * 2**30:
        raise RuntimeError("设备建议的工作集不足 8 GiB")
    b.configure(opts.mode)
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    st = setup(opts.mode, model, Path("run01"), PACK)
    try:
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        for q in opts.prompts or questions():
            if not q.strip():
                continue
            prompt = b.chat(tok, q.strip())
            if len(prompt) > 512:
                print("输入含模板超过 512 token，跳过本题。")
                continue
            before = st.snapshot()
            r = engine.ask(model, tok, st, "local", prompt, opts.tokens, None)
            after = st.snapshot()
            d = r["decode"]
            print(r["text"])
            print(
                f"\n本题输出 {len(r['ids'])} token，预读 {d['issued']} 次，命中 {d['useful']} 次，等待 {1000 * d['io_wait_s']:.0f} ms。"
            )
            if "moves" in after:
                print(
                    f"新增预读 {int(after['promoted'] - before['promoted'])} 次，取消预读 {int(after['skipped'] - before['skipped'])} 次，转移 {after['moves'] - before['moves']} 个缓存槽。总槽数 {sum(after['capacities'])}。"
                )
            print(f"本次进程累计观察 {int(after['updates'])} 个候选。\n", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
