#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$py" -B - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('live.json').read_text())
Path('manifest.json').write_text(json.dumps({k:r[k] for k in ('selected','dataset','checksum','rev')},indent=2))
PY
"$py" -Bu reboot22.py B
"$py" -Bu reboot22.py C
