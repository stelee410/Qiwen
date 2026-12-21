"""Calibrate the number of future top-ranked candidates using real Core ML predictions."""

import json, sys, time, tempfile
from pathlib import Path
import numpy as np
from collections import OrderedDict


def core(x, w):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.models.compute_plan import MLComputePlan

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 384))],
        opset_version=ct.target.macOS15,
    )
    def graph(hidden):
        return mb.conv(x=hidden, weight=w[:, :, None, None], name="gate")

    model = ct.convert(
        graph,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "forecast.mlpackage"
        model.save(str(path))
        compiled = ct.models.utils.compile_model(
            str(path), destination_path=str(Path(td) / "forecast.mlmodelc")
        )
        unit = ct.ComputeUnit.CPU_AND_NE
        plan = MLComputePlan.load_from_path(compiled, compute_units=unit)
        (op,) = [
            v
            for v in plan.model_structure.program.functions["main"].block.operations
            if v.operator_name.endswith(".conv")
        ]
        device = type(
            plan.get_compute_device_usage_for_mlprogram_operation(
                op
            ).preferred_compute_device
        ).__name__
        m = ct.models.CompiledMLModel(compiled, compute_units=unit)
        scores = []
        for z in [np.vstack(x)]:
            v = np.ascontiguousarray(z.T[None, :, None, :])
            scores.append(
                next(iter(m.predict({"hidden": v}).values())).reshape(256, 384).T
            )
        return np.vstack(scores), device


def replay(ids, lengths, count):
    slots = OrderedDict()
    truth = []
    for chunk in np.split(ids, np.cumsum(lengths)[:-1]):
        for j, row in enumerate(chunk):
            if j >= len(chunk) - 128:
                truth.append((set(slots), set(row) - set(slots)))
            for k in row:
                slots[k] = True
                slots.move_to_end(k)
                if len(slots) > count:
                    slots.popitem(last=False)
    return truth


def main(src, out):
    with np.load(src) as d:
        x, ids, s, w, lengths = (d[k] for k in ["x", "ids", "scale", "w", "lengths"])
    counts = json.loads((out / "allocation.json").read_text())["8"]["counts"]
    result = []
    for i in range(1, 40):
        h = np.stack(
            [v[-128:] for v in np.split(x[i - 1], np.cumsum(lengths)[:-1])]
        ) * (s[i] / s[i - 1])
        pred, device = core(h, w[i])
        if not np.isfinite(pred).all():
            raise ValueError("scores")
        order = np.argsort(-pred, axis=-1)[:, :8]
        truth = replay(ids[i], lengths, counts[i])

        def score(k):
            total = hit = 0
            for row, (seen, misses) in zip(order, truth, strict=True):
                chosen = [v for v in row[:k] if v not in seen][:2]
                total += len(chosen)
                hit += len(set(chosen) & misses)
            return [total, hit]

        stats = [score(k) for k in range(9)]
        # Equal cost for a wrong read and benefit for a successful one.
        k = max(range(9), key=lambda j: 2 * stats[j][1] - stats[j][0])
        result.append(
            dict(
                layer=i,
                preferred=device,
                k=k,
                curve=stats,
                missing=sum(len(v[1]) for v in truth),
            )
        )
        print(i, device, k, stats[k], flush=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
