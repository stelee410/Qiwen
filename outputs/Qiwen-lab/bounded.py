import json
from pathlib import Path

from idle import measure

if __name__ == "__main__":
    out = []
    for cap, checkpoints in [
        (512, 1),
        (1024, 1),
        (1024, 1),
        (512, 1),
        (512, 1),
        (1024, 1),
    ]:
        r = measure(False, cap, checkpoints)
        out.append(r)
        print(
            cap,
            r["warm"],
            r["rows"][19],
            r["rows"][-1],
            r["checkpoints"],
            r["last"],
            flush=True,
        )
        Path("bounded.json").write_text(json.dumps(out, indent=2))
