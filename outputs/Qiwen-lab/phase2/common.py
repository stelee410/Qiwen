import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from adapt import adapter, cmd, digest, model
from slots import api, footprint, server

__all__ = [
    "HERE",
    "ROOT",
    "adapter",
    "api",
    "chat",
    "cmd",
    "digest",
    "digest9",
    "encode",
    "footprint",
    "model",
    "q9",
    "save",
    "server",
    "verify",
]

q9 = ROOT / "work/follow/q9.gguf"
digest9 = "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"


def verify(m):
    with m.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != {q9: digest9, model: digest}[m]
        ):
            raise ValueError("GGUF checksum mismatch")


def save(name, obj):
    path = Path(name)
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    p.replace(path)


def chat(text):
    return (
        "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def encode(p, t):
    return api(
        p, "/tokenize", {"content": t, "parse_special": True, "add_special": False}
    )["tokens"]
