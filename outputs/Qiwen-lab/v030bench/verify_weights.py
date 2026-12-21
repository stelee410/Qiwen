import hashlib, json
from pathlib import Path
from prepare import verify, PACK, REV

w = json.loads(Path("../phase6/weights.json").read_text())
assert REV == w["revision"]
assert verify() == w["verified"]
with PACK.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == w["pack_sha256"]
print("Verified expert pack", w["pack_sha256"])
