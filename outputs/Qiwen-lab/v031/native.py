"""Bridge the original quantized MLX layer to a bounded synchronous native pager."""

import ctypes as C
from pathlib import Path
import os, weakref
import numpy as np
import mlx.core as mx
from pager import Paged
from prepare import SIZES

lib = C.CDLL(str(Path(__file__).with_name("pager.dylib")))
ptr = C.c_void_p
lib.new_layer.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(ptr)]
lib.new_layer.restype = ptr
lib.close_layer.argtypes = [ptr]
lib.close_layer.restype = None
lib.route_batch.argtypes = [ptr, ptr, C.c_int, ptr, C.POINTER(C.c_uint64)]
lib.route_batch.restype = C.c_int


class Route:
    def __init__(self, buffers, layer, capacity, fd):
        if SIZES != [524288, 32768, 32768] * 3 or len(buffers) != 9:
            raise ValueError("layout")
        for a, size in zip(buffers, SIZES):
            if (
                a.nbytes != size * capacity
                or not a.flags.c_contiguous
                or not a.flags.writeable
            ):
                raise ValueError("invalid buffer")
        self.buffers = buffers
        self.stat = (C.c_uint64 * 3)()
        self.ctx = lib.new_layer(
            capacity, layer, fd, (ptr * 9)(*[a.ctypes.data for a in buffers])
        )
        if not self.ctx:
            raise ValueError("invalid native layer")
        weakref.finalize(self, lib.close_layer, self.ctx)

    def route(self, indices):
        ids = np.ascontiguousarray(indices, dtype=np.uint32)
        out = np.empty_like(ids)
        error = lib.route_batch(
            self.ctx, ids.ctypes.data, ids.size, out.ctypes.data, self.stat
        )
        if error:
            raise OSError(error, os.strerror(error))
        return out


class Native(Paged):
    def __init__(self, switch, layer, store):
        super().__init__(switch, layer, store)
        self.native = Route(self.buffers, layer, store.count, store.fd)

    def __call__(self, x, indices):
        st = self.store
        if st.failed:
            raise RuntimeError("discard pager after I/O failure")
        try:
            mapped = self.native.route(indices)
        except BaseException:
            st.failed = True
            raise
        unique, miss, ns = self.native.stat
        st.calls += 1
        st.requested += unique
        st.misses += miss
        st.wait += ns * 1e-9
        return self.switch(x, mx.array(mapped, dtype=indices.dtype))
