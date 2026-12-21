#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for dir in phase{4..13} night v028 v029; do
  (
    cd "../$dir"
    echo "=== $dir ==="
    if test -f env.sh; then source env.sh; else export PYTHONPATH="../phase6:../phase7:../phase8:../phase9:../phase2:../phase3:..:../../Qiwen"; fi
    "$py" -B -m unittest discover -v
    if test -f check_view.cjs; then node check_view.cjs; fi
  )
done
(cd ../../Qiwen && echo '=== Qiwen ===' && "$py" -B -m unittest discover -s tests -v)
(cd .. && echo '=== initial ===' && "$py" -B check.py)
"$py" - <<'PY'
import json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    for phase,script in [('phase2','verify.py'),('phase3','results.py')]:
        print('===',phase,'===',flush=True)
        original = Path('..') / phase
        copy = shutil.copytree(original,Path(tmp)/phase)
        subprocess.run([sys.executable,'-B',script],cwd=copy,check=True,stdout=subprocess.DEVNULL)
        assert json.loads((original/'summary.json').read_text())==json.loads((copy/'summary.json').read_text())
        if phase=='phase2':
            subprocess.run(['node','check_view.js'],cwd=copy,check=True)
        else:
            assert (original/'实验对照.html').read_bytes()==(copy/'实验对照.html').read_bytes()
        print('Archived report matched',flush=True)
PY
(
 cd ../v029
 export PYTHONPATH="$PWD/audit:$PWD:$PYTHONPATH"
 "$py" - <<'PY'
import json
from pathlib import Path
from verify import score,replay,read
from threshold import ceiling
p=Path("audit/results")
assert replay()==read("audit/replay.json")
rows,report=score(p)
assert json.loads(json.dumps(rows))==read(p/"rows.json")
assert report==read(p/"summary.json")
assert ceiling()==read("audit/threshold.json")
print("v029 verified 672 archived decisions and 96 audit decisions, including cutoff sweep")
PY
)
"$py" - <<'PY'
import json,runpy,contextlib,io
from pathlib import Path
from unittest.mock import patch
with patch.object(Path,'write_text',autospec=True) as save, contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path('../review/recheck.py',run_name='__main__')
save.assert_called_once()
path, payload = save.call_args.args
assert path.resolve()==Path('../review/recheck.json').resolve()
assert json.loads(path.read_text())==json.loads(payload)
print("35B review matched saved comparisons and long-run results")
PY
