from pathlib import Path
import os,sys,json,subprocess,datetime,psutil
B=Path(__file__).resolve().parents[1]
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
os.environ['PYTHONUTF8']='1'
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[n]='1'
def save(**kw):
    (B/'launcher_status.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**kw)),encoding='utf8')
save(state='starting')
with (B/'queue.log').open('a',encoding='utf8') as log:
    p=subprocess.run([sys.executable,'-X','utf8','-u',str(B/'scripts/run_analysis.py'),'queue'],cwd=B,stdout=log,stderr=subprocess.STDOUT)
save(state='exited',returncode=p.returncode)
raise SystemExit(p.returncode)
