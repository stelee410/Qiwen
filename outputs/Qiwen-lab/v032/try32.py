"""One identity, one process. Keep the scheduler across prompts; reset model KV."""

from pathlib import Path
import argparse, gc, sys
from bench32 import (
    configure,
    system,
    MODEL,
    load_model,
    load_tokenizer,
    chat,
    mx,
    engine,
)
from prepare import PACK


def talk(questions, tokens, mode, serial=False):
    if not 1 <= tokens <= 512:
        raise ValueError("输出限制为 1–512 token")
    if mx.device_info()["max_recommended_working_set_size"] < 8 * 2**30:
        raise RuntimeError("insufficient memory headroom")
    configure(mode)
    tok = load_tokenizer(MODEL)
    model, _ = load_model(MODEL, lazy=True)
    store = system(mode, model, Path("run01"), PACK)
    try:
        if not serial:
            from overlap import Pipelined

            for layer in model.layers:
                layer.mlp = Pipelined(layer.mlp)
        gc.collect()
        mx.eval(model.parameters())
        mx.synchronize()
        for q in questions:
            if not q.strip():
                continue
            ids = chat(tok, q.strip())
            if len(ids) > 512:
                print("本轮跳过，输入含模板超过 512 token。", file=sys.stderr)
                continue
            start = store.snapshot()
            r = engine.ask(model, tok, store, "local", ids, tokens, None)
            end = store.snapshot()
            d = r["decode"]
            print(r["text"])
            print(
                f"\n本题预取 {d['issued']} 次，命中 {d['useful']} 次。冻结策略预计命中 {int(end['hits0'] - start['hits0'])} 次。累计训练样本 {int(end['updates'])}。\n",
                flush=True,
            )
    finally:
        store.close()


def interactive():
    print("每题重置上下文，保留调度学习和专家缓存。输入 /quit 退出并清空学习状态。")
    while True:
        try:
            q = input("› ")
        except EOFError:
            return
        if q.strip() == "/quit":
            return
        yield q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompts", nargs="*")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--frozen", action="store_true")
    p.add_argument(
        "--serial", action="store_true", help="使用首版执行顺序，关闭共享专家提前计算"
    )
    args = p.parse_args()
    talk(
        args.prompts or interactive(),
        args.tokens,
        "frozen" if args.frozen else "online",
        args.serial,
    )
