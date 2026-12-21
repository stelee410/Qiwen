"""Train a per-history two-headed plastic MLP on frozen Qwen representations."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

WIDTH = 2176
STEPS = 60
D = 7680
SHAPES = {"w": (WIDTH, D), "b": (WIDTH,), "v": (28, WIDTH), "c": (28,)}


def features(x):
    a = mx.array(x).reshape(len(x), 3, -1)
    return (a * mx.rsqrt((a * a).mean(-1, keepdims=True) + 1e-6)).reshape(len(x), -1)


def apply(p, x):
    hidden = nn.gelu(x @ p["w"].T + p["b"])
    return hidden @ p["v"].T + p["c"]


def fit(x, base, supervision):
    mx.random.seed(28)
    X = features(x)
    center = X.mean(0)
    scale = mx.rsqrt(mx.mean((X - center) ** 2) + 1e-6)
    X = (X - center) * scale
    y, key = mx.array(supervision).T
    active = key >= 0
    logits = mx.array(base)

    def objective(params):
        z = apply(params, X)
        action = nn.losses.cross_entropy(logits + z[:, :4], y).mean()
        address = nn.losses.cross_entropy(z[:, 4:], mx.maximum(key, 0))
        return action + (address * active).sum() / active.sum()

    weights = {
        "w": mx.random.normal((WIDTH, D)) / np.sqrt(D).item(),
        "b": mx.zeros((WIDTH,)),
        "v": mx.random.normal((28, WIDTH)) * 0.003,
        "c": mx.zeros((28,)),
    }
    updater = optim.Adam(learning_rate=0.0005)
    backward = mx.value_and_grad(objective)
    trace = []
    for j in range(STEPS):
        loss, g = backward(weights)
        weights = updater.apply_gradients(g, weights)
        mx.eval(weights, updater.state, loss)
        if j in (0, 4, 9, 19, 39, 59):
            trace.append([j + 1, loss.item()])
    # Fold affine centering into first layer. No examples, keys, statistics or optimizer on disk.
    weights["w"] = weights["w"] * scale
    weights["b"] = weights["b"] - weights["w"] @ center
    p = {k: np.array(a) for k, a in weights.items()}
    validate(p)
    return p, trace


def validate(p):
    if set(p) != set(SHAPES) or any(
        p[k].shape != s or p[k].dtype != np.float32 or not np.isfinite(p[k]).all()
        for k, s in SHAPES.items()
    ):
        raise ValueError("Expected only finite float32 dense weights and biases")


def predict(p, x):
    validate(p)
    return np.asarray(apply({k: mx.array(v) for k, v in p.items()}, features(x))).copy()
