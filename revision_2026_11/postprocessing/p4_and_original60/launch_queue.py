"""Task Scheduler entrypoint; keep a durable parent log and low CPU priority."""
from pathlib import Path
import datetime
import json
import os
import subprocess
import sys
import psutil

b = Path(__file__).resolve().parents[1]
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
os.environ['PYTHONUTF8'] = '1'
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[name] = '1'
(b / 'launcher_status.json').write_text(json.dumps({
    'pid': os.getpid(), 'state': 'starting',
    'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'python': sys.executable, 'work_directory': str(b), 'priority': 'BelowNormal',
}))
with (b / 'queue.log').open('a', encoding='utf-8') as log:
    result = subprocess.run([sys.executable, '-X', 'utf8', '-u', str(b / 'scripts/postprocess.py'), 'queue'],
                            cwd=b, stdout=log, stderr=subprocess.STDOUT)
(b / 'launcher_status.json').write_text(json.dumps({
    'pid': os.getpid(), 'state': 'exited', 'returncode': result.returncode,
    'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
}))
raise SystemExit(result.returncode)
