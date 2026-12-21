"""Compile the real linear router and compare compute plans with batch=1."""

import sys, json, tempfile, time
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.models.compute_plan import MLComputePlan


def run(cache, filename, fp32=False):
    with np.load(cache / "test.npz", allow_pickle=False) as z:
        v = z["x"][:, :, 0].reshape(-1, 9216).astype("f")
    with np.load(filename + ".npz", allow_pickle=False) as z:
        w = z["w"].reshape(9216, -1).T.astype("f").copy()
        bias = z["bias"].reshape(-1).astype("f")
    expected = v @ w.T + bias

    def classes(a):
        if a.shape[1] == 1:
            return a[:, 0] >= 0
        return a.argmax(1)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 9216))], opset_version=ct.target.macOS15
    )
    def prog(hidden):
        return mb.linear(x=hidden, weight=w, bias=bias, name="scores")

    model = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
        skip_model_load=True,
    )
    report = {}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "gate.mlpackage"
        model.save(str(path))
        compiled = ct.models.utils.compile_model(
            str(path), destination_path=str(Path(td) / "gate.mlmodelc")
        )
        for typ in [
            ct.ComputeUnit.CPU_ONLY,
            ct.ComputeUnit.CPU_AND_NE,
            ct.ComputeUnit.ALL,
        ]:
            plan = MLComputePlan.load_from_path(compiled, compute_units=typ)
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
            m = ct.models.CompiledMLModel(compiled, compute_units=typ)

            def predict(x):
                return next(iter(m.predict({"hidden": x[None]}).values())).ravel()

            for x in v[:12]:
                predict(x)
            us = []
            outputs = []
            for x in v:
                t = time.perf_counter_ns()
                outputs.append(predict(x))
                us.append((time.perf_counter_ns() - t) / 1000)
            outputs = np.array(outputs)
            report[typ.name] = dict(
                plan=ops,
                ms_median=round(np.median(us) / 1000, 5),
                ms_p95=round(np.percentile(us, 95) / 1000, 5),
                n=len(outputs),
                agree=int(np.sum(classes(outputs) == classes(expected))),
                error=float(abs(expected - outputs).max()),
            )
            print(typ.name, report[typ.name], flush=True)
    Path(filename + ("_fp32" if fp32 else "") + "_plan.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], "--fp32" in sys.argv)
