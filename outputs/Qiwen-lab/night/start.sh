#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$py" -B - <<'PY'
from common_night import WORK, END, check
import sys,subprocess,time
check()
with (WORK/'pilot.log').open('ab') as f:
    p=subprocess.Popen(['/usr/bin/caffeinate','-i','-t',str(int(END-time.time())),sys.executable,'-Bu','pilot.py'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    print('started',p.pid)
PY
