"""Isolated shared MLP before the external scalar gate. Two separate Python environments."""

from pathlib import Path
import sys, time, json
import numpy as np

BATCHES = [1, 8, 128]


def measure(op, inputs):
    for i in range(8):
        op(inputs[i % len(inputs)])
    times = []
    outputs = []
    for rep in range(max(3, 40 // len(inputs))):
        for v in inputs:
            start = time.perf_counter_ns()
            pred = op(v)
            times.append((time.perf_counter_ns() - start) / 1000)
            if not rep:
                outputs.append(pred)
    return dict(
        median_us=float(np.median(times)),
        p95_us=float(np.percentile(times, 95)),
        calls=len(times),
    ), outputs


def extract(folder):
    import mlx.core as mx
    from bench import load_model, MODEL

    model, _ = load_model(MODEL, lazy=True)
    layer = model.layers[0].mlp.shared_expert
    x = np.load(folder / "router.npz")["x"]
    data = dict(x=x)
    for name in ["gate_proj", "down_proj", "up_proj"]:
        p = getattr(layer, name)
        assert p.bits == 4
        w = mx.dequantize(
            p.weight,
            p.scales,
            p.biases,
            group_size=p.group_size,
            bits=p.bits,
            mode=p.mode,
        )
        data[name] = np.asarray(w.astype(mx.float32))
    result = {}

    def forward(v):
        y = layer(v)
        mx.eval(y)
        return y

    for b in BATCHES:
        xs = [
            mx.array(v[None, :, :], dtype=layer.gate_proj.scales.dtype)
            for v in np.split(x, len(x) // b)
        ]
        mx.eval(xs)
        result[str(b)], ys = measure(forward, xs)
        data["ref" + str(b)] = np.asarray(
            mx.concatenate(ys, axis=1)[0].astype(mx.float32)
        )
    np.savez(folder / "shared.npz", **data)
    (folder / "shared_mlx.json").write_text(json.dumps(result, indent=2))


def compare(folder):
    import coremltools as ct
    import tempfile
    from coremltools.converters.mil import Builder as mb
    from coremltools.models.compute_plan import MLComputePlan

    result = json.loads((folder / "shared_mlx.json").read_text())
    d = np.load(folder / "shared.npz")
    x = d["x"]
    for b in BATCHES:

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, 2048, 1, b))],
            opset_version=ct.target.macOS15,
        )
        def graph(hidden):
            def project(v, name):
                return mb.conv(x=v, weight=d[name][:, :, None, None], name=name)

            gate = mb.silu(x=project(hidden, "gate_proj"))
            return project(mb.mul(x=gate, y=project(hidden, "up_proj")), "down_proj")

        model = ct.convert(
            graph,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shared.mlpackage"
            model.save(str(path))
            compiled = ct.models.utils.compile_model(
                str(path), destination_path=str(Path(td) / "shared.mlmodelc")
            )
            per = {"mlx": result[str(b)]}
            for unit in (
                ct.ComputeUnit.CPU_ONLY,
                ct.ComputeUnit.CPU_AND_NE,
                ct.ComputeUnit.ALL,
            ):
                plan = MLComputePlan.load_from_path(compiled, compute_units=unit)
                ops = []
                for op in plan.model_structure.program.functions[
                    "main"
                ].block.operations:
                    if op.operator_name == "const":
                        continue
                    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                    if usage:
                        ops.append(
                            [
                                op.operator_name,
                                type(usage.preferred_compute_device).__name__,
                            ]
                        )
                m = ct.models.CompiledMLModel(compiled, compute_units=unit)

                def predict(v):
                    return next(iter(m.predict({"hidden": v}).values()))

                inputs = [
                    np.ascontiguousarray(v.T[None, :, None, :])
                    for v in np.split(x, len(x) // b)
                ]
                stats, ys = measure(predict, inputs)
                out = np.vstack([y.reshape(2048, b).T for y in ys])
                ref = d["ref" + str(b)]
                stats.update(
                    ops=ops,
                    rel_l2=float(np.linalg.norm(out - ref) / np.linalg.norm(ref)),
                    max_abs=float(abs(out - ref).max()),
                )
                per[unit.name] = stats
            print(b, per, flush=True)
            result[str(b)] = per
    (folder / "shared.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    {"mlx": extract, "core": compare}[sys.argv[1]](Path(sys.argv[2]))
