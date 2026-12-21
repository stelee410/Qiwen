"""Get layer-0 router input and reference top-8 for independent calibration tokens."""

import sys, json
from pathlib import Path
import numpy as np
import mlx.core as mx
from bench import load_model, MODEL


def extract(folder):
    ids = json.loads((folder / "routes.json").read_text())["runs"][0]["ids"][:128]
    model, _ = load_model(MODEL, lazy=True)
    net = model.language_model.model
    layer = net.layers[0]
    h = net.embed_tokens(mx.array([ids]))
    a = layer.linear_attn(layer.input_layernorm(h), None, None)
    hidden = layer.post_attention_layernorm(h + a)
    gate = layer.mlp.gate
    weights = mx.dequantize(
        gate.weight,
        gate.scales,
        gate.biases,
        group_size=gate.group_size,
        bits=gate.bits,
        mode=gate.mode,
    )
    assert weights.shape == (256, 2048)
    actions = mx.argpartition(
        mx.softmax(gate(hidden), axis=-1, precise=True), kth=-8, axis=-1
    )[..., -8:]
    mx.eval(weights, hidden, actions)
    np.savez(
        folder / "router.npz",
        x=np.asarray(hidden[0].astype(mx.float32)),
        w=np.asarray(weights.astype(mx.float32)),
        gt=np.sort(np.asarray(actions[0]), axis=-1),
    )
    print(len(ids), weights.shape, gate.bits, gate.group_size)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
