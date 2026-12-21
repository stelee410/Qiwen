"""Read-only Qwen3.5 4B GGUF -> MLX, with an optional readout of the final MLP inputs."""

import gguf
import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from common import api, chat, cmd, encode, model, server, verify


def read_model():
    reader = gguf.GGUFReader(str(model))
    tensors = {t.name: t for t in reader.tensors}
    args = TextModelArgs(
        model_type="qwen3_5",
        hidden_size=2560,
        intermediate_size=9216,
        num_attention_heads=16,
        num_key_value_heads=4,
        vocab_size=248320,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        head_dim=256,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    idx = np.arange(32).reshape(2, 16).T.flatten()
    order = (idx[:, None] * 128 + np.arange(128)).flatten()
    qkv = np.r_[np.arange(4096), 4096 + order]

    def arr(key, axis=0, perm=None):
        t = tensors[key]
        a = gguf.quants.dequantize(t.data, t.tensor_type)
        if perm is not None:
            a = a.take(perm, axis=axis)
        return mx.array(a.astype(np.float16))

    emb = arr("token_embd.weight")
    norm = arr("output_norm.weight")
    layers = []
    for i in range(32):

        def w(key, perm=None, axis=0, i=i):
            return arr(f"blk.{i}.{key}.weight", axis, perm)

        l = DecoderLayer(args, i)
        l.input_layernorm.weight = w("attn_norm")
        l.post_attention_layernorm.weight = w("post_attention_norm")
        for f in ("gate", "up", "down"):
            getattr(l.mlp, f + "_proj").weight = w("ffn_" + f)
        if l.is_linear:
            m = l.linear_attn
            m.in_proj_qkv.weight = w("attn_qkv", qkv)
            m.in_proj_z.weight = w("attn_gate", order)
            m.in_proj_b.weight = w("ssm_beta", idx)
            m.in_proj_a.weight = w("ssm_alpha", idx)
            m.dt_bias = arr(f"blk.{i}.ssm_dt", 0, idx).astype(mx.float32)
            m.A_log = mx.log(-arr(f"blk.{i}.ssm_a", 0, idx).astype(mx.float32))
            m.out_proj.weight = w("ssm_out", order, 1)
            m.norm.weight = w("ssm_norm")
            m.conv1d.weight = w("ssm_conv1d", qkv)[:, :, None]
        else:
            m = l.self_attn
            for f in ("q", "k", "v"):
                getattr(m, f + "_proj").weight = w("attn_" + f)
            m.o_proj.weight = w("attn_output")
            m.q_norm.weight = w("attn_q_norm")
            m.k_norm.weight = w("attn_k_norm")
        l.eval()
        mx.eval(l.parameters())
        layers.append(l)
    return emb, norm, layers


def features(net, rows):
    emb, _norm, layers = net
    ids = mx.array([r + [0] * (max(map(len, rows)) - len(r)) for r in rows])
    x = emb[ids]
    for l in layers[:-1]:
        x = l(x, None if l.is_linear else "causal")
    l = layers[-1]
    x = x + l.self_attn(l.input_layernorm(x), "causal")
    x = x[mx.arange(len(rows)), mx.array([len(r) - 1 for r in rows])]
    z = l.post_attention_layernorm(x)
    v = nn.silu(l.mlp.gate_proj(z)) * l.mlp.up_proj(z)
    u = l.mlp.down_proj(v) + x
    return v.astype(mx.float32), u.astype(mx.float32)


if __name__ == "__main__":
    verify(model)
    with server(cmd, {}, "/health") as (p, _, _):
        rows = []
        for s in [
            "中国的首都是",
            "1+1等于多少？只回答数字。",
            "请只输出一个字母来选择处理工具。A 表示日历，B 表示待办清单。请求：周二九点有会议",
            "法国的首都在哪里？",
            "Translate hello to Chinese",
        ]:
            t = chat(s)
            rows.append(encode(p, t))
            d = api(
                p,
                "/completion",
                {
                    "prompt": t,
                    "n_predict": 1,
                    "n_probs": 5,
                    "temperature": 0,
                    "cache_prompt": False,
                },
            )
            print(
                len(rows[-1]),
                rows[-1][:4],
                d["timings"]["prompt_n"],
                [
                    (x["id"], round(x["logprob"], 2))
                    for x in d["completion_probabilities"][0]["top_logprobs"]
                ],
            )
    net = read_model()
    v, u = features(net, rows)
    scores = (
        mx.fast.rms_norm(u, net[1].astype(mx.float32), 1e-6).astype(mx.float16)
        @ net[0].T
    )
    for r in np.array(scores.astype(mx.float32)):
        print(
            [(int(i), round(float(r[i] - r.max()), 2)) for i in r.argsort()[-5:][::-1]]
        )
