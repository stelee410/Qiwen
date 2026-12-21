"""Local device audit. No private messages, no app database."""

import re, time
from native import verify, model, cmd, server, api, save, read_memory


def compare():
    verify(model)
    runs = []
    for mode in ("auto", "cpu", "cpu", "auto"):
        flags = cmd + ["--load-mode", "none", "--reasoning-budget", "0", "-lv", "5"]
        if mode == "cpu":
            flags += ["-ngl", "0"]
        rows = []
        with server(flags, {}, "/health") as (p, log, pid):
            for i in range(4):
                q = "请继续写出这些数的平方，用逗号分开。" + "，".join(
                    str(x) for x in range(i * 100 + 100, i * 100 + 160)
                )
                started = time.monotonic()
                r = api(
                    p,
                    "/completion",
                    dict(
                        prompt=q,
                        n_predict=32,
                        ignore_eos=True,
                        cache_prompt=False,
                        temperature=0,
                        seed=73,
                    ),
                )
                ms = round(1000 * (time.monotonic() - started), 2)
                t = r["timings"]
                rows.append(
                    dict(
                        ms=ms,
                        n=t["predicted_n"],
                        prefill=t["prompt_n"],
                        prefill_ms=t["prompt_ms"],
                        tps=t["predicted_per_second"],
                    )
                )
            evidence = [
                s
                for s in log.read_text().splitlines()
                if re.search(
                    r"offloaded \d+|offloading \d+|Apple M5|Metal\d+ .*buffer size|Metal\d+ \(",
                    s,
                    re.I,
                )
                and "Users/" not in s
            ]
            runs.append(
                dict(
                    mode=mode, rows=rows, peak=read_memory(pid), evidence=evidence[:14]
                )
            )
            print(mode, rows[-1], evidence[:4], flush=True)
        save("device.json", runs)


def smoke():
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import SparseMoeBlock, TextModelArgs
    from mlx_lm.models.deepseek_v2 import DeepseekV2MoE, ModelArgs

    mx.random.seed(25)
    reports = []
    for kind in ("qwen", "deepseek"):
        if kind == "qwen":
            block = SparseMoeBlock(
                TextModelArgs(
                    hidden_size=128,
                    num_experts=8,
                    num_experts_per_tok=2,
                    moe_intermediate_size=64,
                    shared_expert_intermediate_size=64,
                )
            )
        else:
            block = DeepseekV2MoE(
                ModelArgs(
                    hidden_size=128,
                    n_routed_experts=8,
                    num_experts_per_tok=2,
                    n_shared_experts=1,
                    moe_intermediate_size=64,
                )
            )
            block.gate.weight = mx.random.normal((8, 128)) * 0.1
        x = mx.random.normal((1, 16, 128))
        y = block(x)
        selected = (
            mx.argpartition(-block.gate(x), kth=1, axis=-1)[..., :2]
            if kind == "qwen"
            else block.gate(x)[0]
        )
        mx.eval(y, selected)
        assert (
            y.shape == x.shape
            and bool(mx.all(mx.isfinite(y)))
            and selected.shape == (1, 16, 2)
        )
        reports.append(
            dict(
                model=kind,
                block=type(block).__name__,
                shape=list(y.shape),
                ids=selected.tolist()[0],
            )
        )
    save(
        "mlx.json",
        dict(
            device=str(mx.default_device()),
            metal=mx.metal.is_available(),
            info=mx.device_info(),
            synthetic_blocks=reports,
        ),
    )


if __name__ == "__main__":
    smoke()
    compare()
