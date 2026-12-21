import json, hashlib
from pathlib import Path


def write(p, obj):
    Path(p).write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
