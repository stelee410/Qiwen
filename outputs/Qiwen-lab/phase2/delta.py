"""Differentiable, zero-initialized short-sequence gated delta recurrence for MLX."""

import mlx.core as mx
from mlx import nn
from mlx_lm.models.gated_delta import normalize_qk


def delta(m, x):
    batch, t, _ = x.shape
    qkv = m.conv1d(mx.pad(m.in_proj_qkv(x), [(0, 0), (3, 0), (0, 0)]))
    q, k, v = mx.split(nn.silu(qkv), [2048, 4096], axis=-1)
    q, k = normalize_qk(
        q.reshape(batch, t, 16, 128),
        k.reshape(batch, t, 16, 128),
        inv_scale=128**-0.5,
        eps=1e-6,
    )
    q, k = [
        mx.repeat(z.transpose(0, 2, 1, 3).astype(mx.float32), 2, axis=1) for z in (q, k)
    ]
    v = v.reshape(batch, t, 32, 128).transpose(0, 2, 1, 3).astype(mx.float32)
    beta = (
        mx.sigmoid(m.in_proj_b(x)).transpose(0, 2, 1)[:, :, :, None].astype(mx.float32)
    )
    log_g = -mx.exp(m.A_log) * nn.softplus(m.in_proj_a(x) + m.dt_bias)
    s = mx.cumsum(log_g.transpose(0, 2, 1), axis=-1)
    diff = mx.arange(t)[:, None] - mx.arange(t)
    decay = mx.exp(mx.minimum(s[:, :, :, None] - s[:, :, None, :], 0)) * (diff >= 0)
    kt = k.transpose(0, 1, 3, 2)
    # Solve (I - L)u = beta*v. L is strictly lower triangular, L**t vanishes.
    L = -(k @ kt) * beta * decay * (diff > 0)
    # Block inverse of I-L. Avoid cancellation from powers of a non-normal L.
    size = 1 << (t - 1).bit_length()
    pad = mx.pad(L, [(0, 0), (0, 0), (0, size - t), (0, size - t)])
    p = mx.ones((batch, 32, size, 1, 1))
    n = 1
    while n < size:
        blocks = size // (2 * n)
        ld = pad.reshape(batch, 32, blocks, 2 * n, blocks, 2 * n).transpose(
            2, 4, 0, 1, 3, 5
        )
        j = mx.arange(blocks)
        cross = ld[j, j].transpose(1, 2, 0, 3, 4)[:, :, :, n:, :n]
        first = p[:, :, ::2]
        second = p[:, :, 1::2]
        below = (second @ cross) @ first
        p = mx.concatenate(
            [
                mx.concatenate([first, mx.zeros_like(first)], -1),
                mx.concatenate([below, second], -1),
            ],
            -2,
        )
        n *= 2
    u = p[:, :, 0, :t, :t] @ (beta * v)
    y = (((q @ kt) * decay) @ u).transpose(0, 2, 1, 3).astype(x.dtype)
    return m.out_proj(
        m.norm(y, m.in_proj_z(x).reshape(batch, t, 32, 128)).reshape(batch, t, -1)
    )
