"""Single-stream MLX expert pager. Each model forward must finish before the next."""

import fcntl
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from prepare import FIELDS, LAYERS, PACK, STRIDE, N


class Slots:
    def __init__(self, count):
        if not 1 <= count <= N:
            raise ValueError(count)
        self.capacity = count
        self.lru = OrderedDict()

    def route(self, ids):
        unique = dict.fromkeys(ids)
        if len(unique) > self.capacity:
            raise ValueError("shorten prefill to fit all selected experts")
        # Protect every hit before eviction, even hits appearing after a miss.
        pending = []
        for e in unique:
            if not 0 <= e < N:
                raise ValueError(e)
            if e in self.lru:
                self.lru.move_to_end(e)
            else:
                pending.append(e)
        loads = []
        for e in pending:
            slot = (
                len(self.lru)
                if len(self.lru) < self.capacity
                else self.lru.popitem(last=False)[1]
            )
            self.lru[e] = slot
            loads.append((e, slot))
        return [self.lru[e] for e in ids], loads, len(unique)


class Store:
    def __init__(self, count, path=PACK, workers=8, nocache=True):
        if path.stat().st_size != STRIDE * N * LAYERS:
            raise ValueError("invalid expert file")
        self.count = count
        self.fd = os.open(path, os.O_RDONLY)
        if nocache:
            fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.calls = self.requested = self.misses = 0
        self.wait = 0.0
        self.failed = False

    def close(self):
        self.pool.shutdown(wait=True)
        os.close(self.fd)

    def read(self, offset, buffers):
        n = os.preadv(self.fd, buffers, offset)
        if n != STRIDE:
            raise OSError(f"short read {n}/{STRIDE}")

    def stats(self):
        return {
            "layer_calls": self.calls,
            "unique_requests": self.requested,
            "misses": self.misses,
            "io_wait_s": self.wait,
            "requested_bytes": self.misses * STRIDE,
        }


class Paged:
    def __init__(self, switch, layer, store):
        self.switch = switch
        self.layer = layer
        self.store = store
        self.slots = Slots(store.count)
        # The MLX arrays own their storage. NumPy views expose the same unified
        # memory to preadv. Never mutate in-flight arrays or use async generation.
        arrays = []
        for p, k, shape, t in FIELDS:
            proj = getattr(switch, p)
            old = getattr(proj, k)
            dtype = mx.uint32 if t == "U32" else mx.bfloat16
            if (old.shape, old.dtype, proj.bits, proj.group_size, proj.mode) != (
                (N, *shape),
                dtype,
                4,
                64,
                "affine",
            ):
                raise ValueError(f"unexpected quantization at {layer}/{p}/{k}")
            raw = mx.zeros(
                (store.count, *shape), dtype=mx.uint32 if t == "U32" else mx.uint16
            )
            setattr(proj, k, raw.view(dtype))
            arrays.append(raw)
        mx.eval(*arrays)
        self.buffers = [np.asarray(a) for a in arrays]
        if not all(
            a.flags.writeable and a.flags.c_contiguous and not a.flags.owndata
            for a in self.buffers
        ):
            raise RuntimeError("MLX shared views unavailable")

    def __call__(self, x, indices):
        store = self.store
        if store.failed:
            raise RuntimeError("discard a pager after an I/O error")
        ids = np.asarray(indices).reshape(-1).tolist()
        mapped, loads, unique = self.slots.route(ids)
        store.calls += 1
        store.requested += unique
        if loads:
            start = time.perf_counter()
            store.misses += len(loads)
            try:
                jobs = [
                    store.pool.submit(
                        store.read,
                        (self.layer * N + e) * STRIDE,
                        [a[slot] for a in self.buffers],
                    )
                    for e, slot in loads
                ]
                for job in jobs:
                    job.result()
            except BaseException:
                store.failed = True
                raise
            store.wait += time.perf_counter() - start
        local = mx.array(mapped, dtype=indices.dtype).reshape(indices.shape)
        return self.switch(x, local)


def install(model, store):
    if len(model.layers) != LAYERS:
        raise ValueError("wrong layer count")
    for i, layer in enumerate(model.layers):
        mlp = layer.mlp
        if (mlp.num_experts, mlp.top_k) != (N, 8):
            raise ValueError("wrong router")
        mlp.switch_mlp = Paged(mlp.switch_mlp, i, store)
