"""Supplementary experiment. Schedule the shared MLP before waiting for disk."""

from pathlib import Path
import sys, json
import bench32 as b
import adaptive
import mlx.core as mx
from engine import sha


class Pipelined:
    def __init__(self, mlp):
        self.m = mlp
        assert mlp.sharding_group is None

    def __call__(self, x):
        m = self.m
        pager = m.switch_mlp
        st = pager.store
        if not st.decoding:
            return m(x)
        if st.failed:
            raise RuntimeError("failed stream")
        p = mx.softmax(m.gate(x), axis=-1, precise=True)
        ids = mx.stop_gradient(
            mx.argpartition(p, kth=-m.top_k, axis=-1)[..., -m.top_k :]
        )
        try:
            if pager.target:
                target, gate, ratio, k = pager.target
                pred = gate(x * ratio).astype(mx.float32)
                mx.async_eval(ids, pred)
            else:
                mx.async_eval(ids)
            # Form the independent graph while the GPU routes this layer.
            scores = mx.take_along_axis(p, ids, axis=-1)
            if m.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            shared = mx.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x)
            if pager.target:
                target.advise(pred, k, st.online)
            # Only launch immutable shared tensors. Evictable routed tensors
            # are consumed synchronously by the next router or final eval.
            mx.async_eval(shared, scores)
            local = pager.r.execute(ids)
        except BaseException:
            st.failed = True
            raise
        unique, miss, ns, issued, used, ready, join = pager.r.stat
        st.calls += 1
        st.requested += unique
        st.misses += miss
        st.wait += ns * 1e-9
        st.issued += issued
        st.used += used
        st.ready += ready
        st.join += join
        y = pager.switch(x, mx.array(local, dtype=ids.dtype))
        return (y * scores[..., None]).sum(axis=-2) + shared


def pipeline(model, store, counts, policy, online):
    orig(model, store, counts, policy, online)
    for l in model.layers:
        l.mlp = Pipelined(l.mlp)


orig = adaptive.install
if __name__ == "__main__":
    path = Path(sys.argv[1])
    adaptive.install = pipeline
    b.run(path, sys.argv[2], sys.argv[3])
    data = json.loads(path.read_text())
    data["source"]["overlap.py"] = sha(__file__)
    path.write_text(json.dumps(data, ensure_ascii=False))
