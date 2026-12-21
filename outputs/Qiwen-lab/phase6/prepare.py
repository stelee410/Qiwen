"""Verify the pinned MLX checkpoint and transpose routed tensors into SSD records."""

import fcntl
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[3] / "work/phase6"
REV = "1e20fd8d42056f870933bf98ca6211024744f7ec"
MODEL = WORK / "model"
SHAPE = {"down_proj": (2048, 512), "gate_proj": (512, 2048), "up_proj": (512, 2048)}
FIELDS = [
    (p, k, (r, c // (8 if k == "weight" else 64)), "U32" if k == "weight" else "BF16")
    for p, (r, c) in SHAPE.items()
    for k in ("weight", "scales", "biases")
]
SIZES = [a * b * (4 if t == "U32" else 2) for _, _, (a, b), t in FIELDS]
STRIDE = sum(SIZES)
LAYERS, N = 40, 256
PACK = WORK / "experts.bin"


def verify():
    info = json.loads((WORK / "hf.json").read_text())
    if info["sha"] != REV:
        raise ValueError("checkpoint revision changed")
    checked = {}
    for f in info["siblings"]:
        name = f["rfilename"]
        if name.startswith(".") or name.endswith(".md"):
            continue
        path = MODEL / name
        if (
            not path.is_file()
            or path.stat().st_size != f["size"]
            or Path(str(path) + ".aria2").exists()
        ):
            raise ValueError(f"incomplete {name}")
        if "lfs" in f:
            with path.open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            expected = f["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(
                f"blob {f['size']}\0".encode() + path.read_bytes()
            ).hexdigest()
            expected = f["blobId"]
        if digest != expected:
            raise ValueError(f"hash failed {name}")
        checked[name] = digest
        print("verified", name, flush=True)
    return checked


def headers():
    table = {}
    for p in sorted(MODEL.glob("model-*.safetensors")):
        with p.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            for k, v in json.loads(f.read(length)).items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                table[k] = (p, 8 + length + a, b - a, v["shape"], v["dtype"])
    if {k: v[0].name for k, v in table.items()} != json.loads(
        (MODEL / "model.safetensors.index.json").read_text()
    )["weight_map"]:
        raise ValueError("index mismatch")
    return table


def layout(table):
    for i in range(LAYERS):
        for (p, k, shape, t), s in zip(FIELDS, SIZES):
            key = f"language_model.model.layers.{i}.mlp.switch_mlp.{p}.{k}"
            file, offset, size, dims, dtype = table[key]
            if (dims, dtype, size) != ([N, *shape], t, s * N):
                raise ValueError(key)
            yield file, offset, size, s


def pack():
    hashes = verify()
    table = headers()
    fields = iter(layout(table))
    temp = PACK.with_suffix(".tmp")
    block = np.empty((N, STRIDE), np.uint8)
    digest = hashlib.sha256()
    with temp.open("wb", buffering=0) as out:
        fcntl.fcntl(out, fcntl.F_NOCACHE, 1)
        for i in range(LAYERS):
            start = 0
            for _ in FIELDS:
                p, offset, size, s = next(fields)
                with p.open("rb") as f:
                    data = np.fromfile(f, dtype=np.uint8, count=size, offset=offset)
                block[:, start : start + s] = data.reshape(N, s)
                start += s
            digest.update(block)
            if out.write(block) != block.nbytes:
                raise OSError("short write")
            print("packed", i + 1, flush=True)
        os.fsync(out.fileno())
    temp.replace(PACK)
    meta = {
        "revision": REV,
        "verified": hashes,
        "pack_sha256": digest.hexdigest(),
        "expert_bytes": STRIDE,
        "pack_bytes": PACK.stat().st_size,
        "text_bytes": sum(
            v[2] for k, v in table.items() if k.startswith("language_model.")
        ),
    }
    Path(__file__).with_name("weights.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )


if __name__ == "__main__":
    pack()
