"""Inspect Core ML placement and agreement of a real Qwen layer-0 MoE router."""

import sys, json, time, tempfile
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.models.compute_plan import MLComputePlan


def probe(src, batch):
    x, w, gt = (src[k] for k in ("x", "w", "gt"))

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 2048, 1, batch))],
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
    report = {}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "router.mlpackage"
        model.save(str(path))
        compiled = ct.models.utils.compile_model(
            str(path), destination_path=str(Path(td) / "router.mlmodelc")
        )
        for unit in (
            ct.ComputeUnit.CPU_ONLY,
            ct.ComputeUnit.CPU_AND_NE,
            ct.ComputeUnit.ALL,
        ):
            plan = MLComputePlan.load_from_path(compiled, compute_units=unit)
            ops = []
            for op in plan.model_structure.program.functions["main"].block.operations:
                if op.operator_name == "const":
                    continue
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage:
                    ops.append(
                        dict(
                            op=op.operator_name,
                            preferred=type(usage.preferred_compute_device).__name__,
                            supported=[
                                type(d).__name__
                                for d in usage.supported_compute_devices
                            ],
                        )
                    )
            m = ct.models.CompiledMLModel(compiled, compute_units=unit)

            def run(v):
                return (
                    next(iter(m.predict({"hidden": v}).values())).reshape(256, batch).T
                )

            inputs = [
                np.ascontiguousarray(v.T[None, :, None, :])
                for v in np.split(x, len(x) // batch)
            ]
            for _ in range(6):
                run(inputs[0])
            times = []
            outputs = []
            for rep in range(3):
                for v in inputs:
                    t = time.perf_counter_ns()
                    out = run(v)
                    times.append((time.perf_counter_ns() - t) / 1e3)
                    if not rep:
                        outputs.append(out)
            ids = np.sort(
                np.argpartition(np.vstack(outputs), -8, axis=-1)[:, -8:], axis=-1
            )
            report[unit.name] = dict(
                ops=ops,
                us_median=float(np.median(times)),
                us_p95=float(np.percentile(times, 95)),
                agree=int((ids == gt).all(1).sum()),
                n=len(gt),
            )
            print(batch, unit.name, report[unit.name], flush=True)
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with np.load(folder / "router.npz") as src:
        result = {str(batch): probe(src, batch) for batch in (1, 8)}
    (folder / "core.json").write_text(json.dumps(result, indent=2))
