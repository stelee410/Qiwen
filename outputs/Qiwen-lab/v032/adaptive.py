"""One serial MLX session. Speculation is limited to two excluded slots per layer."""

import ctypes as C
import os, weakref, hashlib
from pathlib import Path
import numpy as np
import mlx.core as mx
from prepare import SIZES, STRIDE
from pager import Store, Paged

lib = C.CDLL(str(Path(__file__).with_suffix(".dylib")))
P = C.c_void_p
lib.create.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(P)]
lib.create.restype = P
for fn in [lib.destroy, lib.drain]:
    fn.argtypes = [P]
    fn.restype = None
lib.route.argtypes = [P, P, C.c_int, P, C.POINTER(C.c_uint64)]
lib.route.restype = C.c_int
lib.forecast.argtypes = [P, P, C.c_int]
lib.forecast.restype = C.c_int


lib.advise.argtypes = [P, P, C.c_int, C.c_int, C.c_int]
lib.advise.restype = C.c_int
lib.inspect_layer.argtypes = [P, P, P]
lib.inspect_layer.restype = None
FIELDS = (
    "steps",
    "examples",
    "loss",
    "loss0",
    "reads",
    "hits",
    "reads0",
    "hits0",
    "changed",
    "updates",
)


def release(ctx, hold):
    # Keep all MLX backing arrays alive until dispatch has finished.
    lib.destroy(ctx)


class Route:
    def __init__(self, buffers, index, capacity, fd):
        if SIZES != [524288, 32768, 32768] * 3 or len(buffers) != 9:
            raise ValueError("layout")
        for v, n in zip(buffers, SIZES):
            if (
                v.nbytes != (capacity + 2) * n
                or not v.flags.c_contiguous
                or not v.flags.writeable
            ):
                raise ValueError("bad slot storage")
        self.ctx = lib.create(
            capacity, index, fd, (P * 9)(*[v.ctypes.data for v in buffers])
        )
        if not self.ctx:
            raise ValueError("layer")
        self.stat = (C.c_uint64 * 7)()
        self.free = weakref.finalize(self, release, self.ctx, buffers)

    def predict(self, ids):
        v = np.ascontiguousarray(ids, dtype=np.uint32)
        code = lib.forecast(self.ctx, v.ctypes.data, v.size)
        if code:
            raise OSError(code, os.strerror(code))

    def advise(self, scores, width, online):
        v = np.ascontiguousarray(scores, dtype=np.float32)
        code = lib.advise(self.ctx, v.ctypes.data, v.size, width, int(online))
        if code:
            raise OSError(code, os.strerror(code))

    def inspect(self):
        stats = np.empty(10, dtype=np.float64)
        weights = np.empty(261, dtype=np.float32)
        lib.inspect_layer(self.ctx, stats.ctypes.data, weights.ctypes.data)
        return stats, weights

    def execute(self, ids):
        v = np.ascontiguousarray(ids, dtype=np.uint32)
        out = np.empty_like(v)
        code = lib.route(self.ctx, v.ctypes.data, v.size, out.ctypes.data, self.stat)
        if code:
            raise OSError(code, os.strerror(code))
        return out


class Session(Store):
    def __init__(self, path):
        super().__init__(1, path=path)
        self.decoding = False
        self.issued = self.used = self.ready = self.join = 0
        self.routes = []

    def snapshot(self):
        stats, state = map(np.stack, zip(*(r.inspect() for r in self.routes)))
        result = dict(zip(FIELDS, stats.sum(axis=0).tolist(), strict=True))
        result.update(
            weight_norm=float(np.linalg.norm(state)),
            sha=hashlib.sha256(state.tobytes()).hexdigest(),
            per_layer=stats.tolist(),
            global_weights=state[:, :5].tolist(),
        )
        return result

    def stats(self):
        d = super().stats()
        d.update(
            issued=self.issued,
            useful=self.used,
            ready=self.ready,
            join_ns=self.join,
            requested_bytes=(self.misses + self.issued - self.used) * STRIDE,
        )
        return d

    def close(self):
        for r in self.routes:
            lib.drain(r.ctx)
        super().close()


class Ahead(Paged):
    def __init__(self, layer, i, store, n):
        store.count = n + 2
        super().__init__(layer.mlp.switch_mlp, i, store)
        self.r = Route(self.buffers, i, n, store.fd)
        store.routes.append(self.r)
        self.target = None

    def __call__(self, x, indices):
        s = self.store
        if s.failed:
            raise RuntimeError("discard failed session")
        try:
            if self.target and s.decoding:
                target, gate, ratio, k = self.target
                future = gate(x * ratio).astype(mx.float32)
                mx.eval(indices, future)
                target.advise(future, k, s.online)
            local = self.r.execute(indices)
        except BaseException:
            s.failed = True
            raise
        unique, miss, ns, issued, used, ready, join = self.r.stat
        s.calls += 1
        s.requested += unique
        s.misses += miss
        s.wait += ns * 1e-9
        s.issued += issued
        s.used += used
        s.ready += ready
        s.join += join
        return self.switch(x, mx.array(local, dtype=indices.dtype))


def install(model, store, counts, policy, online):
    layers = model.layers
    assert len(layers) == len(counts) == 40 and len(policy) == 39
    for i, (l, n) in enumerate(zip(layers, counts)):
        assert l.mlp.num_experts == 256 and l.mlp.top_k == 8
        l.mlp.switch_mlp = Ahead(l, i, store, n)
    store.online = online
    if len(policy) == 39:
        for i, row in enumerate(policy, 1):
            cur = layers[i - 1]
            nxt = layers[i]
            assert row["layer"] == i and 0 <= row["k"] <= 8
            ratio = (
                nxt.post_attention_layernorm.weight
                / cur.post_attention_layernorm.weight
            )
            mx.eval(ratio)
            cur.mlp.switch_mlp.target = (
                store.routes[i],
                nxt.mlp.gate,
                ratio,
                row["k"],
            )
