"""One reversible rank-1 update to Qwen3.5 FFN. Synthetic one-token task, no real tools."""

import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from slots import api, server

digest = "81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490"
model = Path.home() / ".ollama/models/blobs" / ("sha256-" + digest)
cmd = [
    "/Applications/Ollama.app/Contents/Resources/llama-server",
    "--model",
    str(model),
    "--host",
    "127.0.0.1",
    "--port",
    "{port}",
    "--no-webui",
    "--offline",
    "-c",
    "2048",
    "-np",
    "1",
    "--cache-ram",
    "0",
    "--ctx-checkpoints",
    "0",
    "--no-mmproj",
]


def adapter(file, A, B, name="blk.31.ffn_down.weight"):
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    def kv(key, val):
        return s(key) + struct.pack("<I", 8) + s(val)

    def pad(b):
        return b + b"\0" * (-len(b) % 32)

    b = (
        struct.pack("<4sIQQ", b"GGUF", 3, 2, 4)
        + kv("general.architecture", "qwen35")
        + kv("general.type", "adapter")
        + kv("adapter.type", "lora")
        + s("adapter.lora.alpha")
        + struct.pack("<If", 6, A.shape[0])
    )
    data = b""
    for suffix, m in (("a", A), ("b", B)):
        b += s(name + ".lora_" + suffix) + struct.pack(
            "<IQQIQ", 2, m.shape[1], m.shape[0], 0, len(data)
        )
        data += pad(m.astype("<f4").tobytes())
    Path(file).write_bytes(pad(b) + data)


def vec():
    # Offsets specific to this verified GGUF: output_norm f32 followed by
    # token_embd Q6_K, 10 blocks per token, 210 bytes per block. Read A/B only.
    with model.open("rb") as f:
        f.seek(11984256 + 2188828672 - 10240)
        norm = np.frombuffer(f.read(10240), "<f4")
        f.seek(32 * 2100, 1)
        data = np.frombuffer(f.read(4200), np.uint8).reshape(20, 210)
        low = data[:, :128].reshape(20, 2, 2, 32)
        high = data[:, 128:192].reshape(20, 2, 1, 32)
        scales = data[:, 192:208].view("i1").astype(np.float32)
        d = data[:, 208:].copy().view("<f2").astype(np.float32)
        lo = np.concatenate([low & 15, low >> 4], axis=2)
        hi = high >> np.arange(0, 8, 2).reshape(1, 1, 4, 1) & 3
        quant = (lo + 16 * hi - 32).reshape(20, 16, 16)
        c = (quant * (d * scales)[:, :, None]).reshape(2, 2560)
    assert np.all(np.isfinite(norm)) and c.shape == (2, 2560)
    d = (c[0] - c[1]) * norm
    return d / np.linalg.norm(d)


train = [
    "周一提醒我整理资料",
    "明天记得寄快递",
    "提醒我周五复查订单",
    "下周二提醒我给花浇水",
    "周六去取外套，提醒我一下",
    "周三记得给小林回电话",
]
unseen = [
    "周五提醒我交电费",
    "下周一提醒我带伞",
    "明天提示我确认预算",
    "请在周日提醒我洗车",
    "周六去超市，别让我忘了",
    "到周二记得核对发票",
    "明天提醒我买菜",
    "星期三提醒我续签合同",
    "下星期四要看报告，记得提醒",
    "周一提醒我查信箱",
    "提醒我后天备份相册",
    "记得周末还书",
]
controls = [
    "明早九点和设计师开会",
    "周二三点面试，加入日历",
    "周四下午两点到四点产品评审",
    "周一十点预约看牙",
    "下周五早上八点航班，记到日历",
    "周三十一点客户电话会议",
]
explicit = [
    "把修车放到待办清单",
    "新建任务，整理书架",
    "买一盒牛奶，记到清单里",
    "待办事项增加提交报告",
    "把取包裹列为待办",
    "帮我记录一项待办，复查账单",
]
tests = (
    [("new", q, "B") for q in unseen]
    + [("calendar", q, "A") for q in controls]
    + [("todo", q, "B") for q in explicit]
)
tests += [("swap_" + g, q, "B" if y == "A" else "A") for g, q, y in tests]


def predict(port, q, swap=False, hint=False):
    mapping = "A 表示待办清单，B 表示日历。" if swap else "A 表示日历，B 表示待办清单。"
    rule = (
        "用户偏好：有日期但未指定具体时刻的个人提醒用待办清单，指定时刻的预约和会议用日历。"
        if hint
        else ""
    )
    text = (
        "<|im_start|>user\n请只输出一个字母来选择处理工具。"
        + mapping
        + rule
        + "请求："
        + q
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    d = api(
        port,
        "/completion",
        {"prompt": text, "n_predict": 1, "temperature": 0, "cache_prompt": False},
    )
    return d["content"]


def run(port):
    def set_scale(s):
        if not api(port, "/lora-adapters", [{"id": 0, "scale": s}])["success"]:
            raise RuntimeError("Adapter update failed")

    def evaluate(s, hint=False):
        set_scale(s)
        return [predict(port, q, g.startswith("swap_"), hint) for g, q, y in tests]

    assert [api(port, "/tokenize", {"content": v})["tokens"] for v in "AB"] == [
        [32],
        [33],
    ]
    # Fit one scalar on six user corrections. Include zero; break ties by smallest magnitude.
    scores = []
    for s in [0, 0.5, -0.5, 1, -1, 2, -2, 4, -4, 8, -8]:
        set_scale(s)
        pred = [predict(port, q) for q in train]
        scores.append({"scale": s, "hits": pred.count("B"), "pred": pred})
    best = max(scores, key=lambda row: row["hits"])["scale"]
    print("fitted", best, scores, flush=True)
    results = {
        "base": evaluate(0),
        "adapted": evaluate(best),
        "rollback": evaluate(0),
        "prompt": evaluate(0, True),
    }
    stats = {}
    for name, outputs in results.items():
        stats[name] = {
            g: sum(p == y for (group, q, y), p in zip(tests, outputs) if g == group)
            for g in sorted({r[0] for r in tests})
        }
    print(stats, flush=True)
    return {
        "scale": best,
        "train": train,
        "scores": scores,
        "tests": tests,
        "results": results,
        "stats": stats,
        "rollback_exact": results["base"] == results["rollback"],
    }


if __name__ == "__main__":
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected model")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rank1.gguf"
        a = np.random.default_rng(42).normal(size=(1, 9216)) * 0.01
        b = vec()[:, None]
        adapter(path, a, b)
        with server(
            cmd + ["--lora", str(path), "--lora-init-without-apply"], {}, "/health"
        ) as (port, log, pid):
            result = run(port)
            result.update(adapter_bytes=path.stat().st_size, model=digest)
            Path("adapt.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2)
            )
