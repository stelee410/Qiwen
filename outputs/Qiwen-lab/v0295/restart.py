"""Cold decoder: input features plus frozen initial weights and one 100-number adapter."""

import numpy as np


def decode(logits, context, old, adapter):
    if context not in (0, 1, 2):
        raise ValueError("missing context")
    unit = logits / np.maximum(np.linalg.norm(logits, axis=1, keepdims=True), 1.0e-10)
    blocks = adapter.reshape(4, 5, 5)
    delta = unit @ (np.sqrt(0.6) * blocks[0] + np.sqrt(0.4) * blocks[context + 1])
    prior = np.eye(5)[old[context % 2, logits.argmax(axis=1)].argmax(axis=1)]
    return (2 * prior + delta).argmax(axis=1)


def cold():
    with np.load("research.npz", allow_pickle=False) as trained:
        assert set(trained.files) == {
            "adapter",
            "original",
            "weights",
            "center",
            "spread",
            "mean",
            "proto",
            "rule",
        }

        def norm(a):
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)

        with np.load("cache/0.npz") as x:
            raw = [
                x["hidden"][:, i, j : j + 2].astype(float).mean(1)
                for i in range(4)
                for j in [0, 2]
            ] + [x["end"].astype(float), x["pool"][:, -1].astype(float)]
            blocks = [
                norm(norm(a) - c) for a, c in zip(raw, trained["center"], strict=True)
            ]
            l = x["logits"].astype(float).reshape(-1, 2, 2, 3)
            choices = (l - l.mean(-1, keepdims=True)).mean(2).reshape(-1, 6)
            q = np.hstack(
                [
                    np.sqrt(0.55) * norm(np.hstack(blocks[:8])),
                    np.sqrt(0.30)
                    * norm((choices - trained["mean"]) / trained["spread"]),
                    np.sqrt(0.15) * norm(np.hstack(blocks[8:])),
                ]
            )
            logits = q @ trained["weights"]
            return np.stack(
                [
                    decode(logits, c, trained["original"], trained["adapter"])
                    for c in range(3)
                ]
            )


if __name__ == "__main__":
    np.save("restart.npy", cold())
