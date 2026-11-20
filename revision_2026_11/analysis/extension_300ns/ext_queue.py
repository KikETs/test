#!/usr/bin/env python3
"""iScience revision: extend selected 100 ns production runs (same tpr physics, more steps).

Subcommands
  prepare   copy production.tpr/.cpt from the NAS archive, verify sha256 and checkpoint time (100 ns),
            build extend.tpr with `gmx convert-tpr -until`, and require that only nsteps changed.
  bench     short throughput test (no files kept) for 1 vs N concurrent runs.
  run       queue: run jobs with N concurrent mdrun slots (each pinned to its own cores), resume from
            extend.cpt if present, verify final checkpoint time, then archive to the NAS with sha256 receipts.
  status    print per-job state.

Physics/run settings are taken unchanged from the original production tpr and mdrun flags
(-ntmpi 1 -pin on -nb gpu -pme gpu); bonded and update run on the GPU (-bonded gpu -update gpu),
which changes performance only. Raw outputs are kept on this server.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, threading, time, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
GMX = '/usr/local/gromacs/bin/gmx'
ARCH = Path('/mnt/iscience_archive/김영규/동역학 결과')
OUT_ARCH = ARCH / 'iScience_extension_300ns_20261113'
JOBS = BASE / 'jobs.tsv'
STATE = BASE / 'state'

def now(): return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(buf), b''): h.update(b)
    return h.hexdigest()
def jobs():
    out = []
    for line in JOBS.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'): continue
        jid, src, until, prio = line.split('\t')
        out.append(dict(id=jid, src=ARCH / src, until_ps=int(until), priority=int(prio)))
    return sorted(out, key=lambda j: (j['priority'], j['id']))
def jdir(j): return BASE / 'jobs' / j['id']
def save_state(j, **kw):
    STATE.mkdir(exist_ok=True); p = STATE / (j['id'] + '.json')
    s = json.loads(p.read_text()) if p.exists() else {}
    s.update(kw, updated=now()); p.write_text(json.dumps(s, indent=1, ensure_ascii=False))
    return s
def load_state(j):
    p = STATE / (j['id'] + '.json'); return json.loads(p.read_text()) if p.exists() else {}
def cpt_time_ps(cpt):
    r = subprocess.run([GMX, 'dump', '-cp', str(cpt)], capture_output=True, text=True)
    m = re.search(r'^\s*t\s*=\s*([0-9.eE+-]+)', r.stdout, re.M)
    return float(m.group(1)) if m else None

def prepare(args):
    for j in jobs():
        d = jdir(j); d.mkdir(parents=True, exist_ok=True)
        rec = {}
        for f in ('production.tpr', 'production.cpt'):
            s = j['src'] / f
            if not s.exists(): sys.exit(f'[{j["id"]}] missing source {s}')
            t = d / f
            if not t.exists() or sha(t) != sha(s): shutil.copy2(s, t)
            a, b = sha(s), sha(t)
            if a != b: sys.exit(f'[{j["id"]}] sha mismatch {f}')
            rec[f] = a
        t0 = cpt_time_ps(d / 'production.cpt')
        if t0 is None or abs(t0 - 100000.0) > 1e-3: sys.exit(f'[{j["id"]}] checkpoint time {t0} != 100000 ps')
        r = subprocess.run([GMX, 'convert-tpr', '-s', 'production.tpr', '-until', str(j['until_ps']), '-o', 'extend.tpr'],
                           cwd=d, capture_output=True, text=True)
        if r.returncode: sys.exit(f'[{j["id"]}] convert-tpr failed\n{r.stderr[-2000:]}')
        c = subprocess.run([GMX, 'check', '-s1', 'production.tpr', '-s2', 'extend.tpr'], cwd=d, capture_output=True, text=True)
        diff = [l.strip() for l in (c.stdout + c.stderr).splitlines() if l.strip().startswith('inputrec->') or re.match(r'^\s*\S+\s+\(.*\)\s+-\s+\(.*\)', l)]
        changed = sorted({re.split(r'[\s(]', l.replace('inputrec->', ''), 1)[0] for l in diff})
        (d / 'tpr_diff.txt').write_text('\n'.join(diff) + '\n')
        if changed != ['nsteps']: sys.exit(f'[{j["id"]}] tpr differences beyond nsteps: {changed}')
        st = save_state(j, phase='prepared', source=str(j['src']), source_sha256=rec, checkpoint_time_ps=t0,
                        until_ps=j['until_ps'], extend_tpr_sha256=sha(d / 'extend.tpr'), tpr_changed=changed)
        print(f'[{j["id"]}] prepared: 100 ns checkpoint OK, extend to {j["until_ps"]/1000:.0f} ns, only nsteps changed')

def mdrun_cmd(j, slot, ntomp, nslots):
    d = jdir(j)
    cpi = 'extend.cpt' if (d / 'extend.cpt').exists() else 'production.cpt'
    return [GMX, 'mdrun', '-s', 'extend.tpr', '-cpi', cpi, '-deffnm', 'extend', '-noappend',
            '-ntmpi', '1', '-ntomp', str(ntomp), '-pin', 'on', '-pinoffset', str(slot * ntomp), '-pinstride', '1',
            '-cpt', '5', '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'gpu', '-update', 'gpu', '-gpu_id', '0']

def bench(args):
    """Throughput for k concurrent runs (k = 1..N); 100,000 steps each, outputs deleted."""
    js = jobs()[:args.slots]
    tmp = BASE / 'bench'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    ntomp_full = args.threads
    res = {}
    for k in range(1, args.slots + 1):
        ntomp = ntomp_full // k; procs = []
        for i in range(k):
            w = tmp / f'k{k}_{i}'; w.mkdir()
            for f in ('extend.tpr', 'production.cpt'): shutil.copy2(jdir(js[i]) / f, w / f)
            cmd = [GMX, 'mdrun', '-s', 'extend.tpr', '-cpi', 'production.cpt', '-deffnm', 'b', '-noappend', '-nsteps', '100000', '-resethway',
                   '-ntmpi', '1', '-ntomp', str(ntomp), '-pin', 'on', '-pinoffset', str(i * ntomp), '-pinstride', '1',
                   '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'gpu', '-update', 'gpu', '-gpu_id', '0']
            procs.append((w, subprocess.Popen(cmd, cwd=w, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        perf = []
        for w, p in procs:
            p.wait(); logs = sorted(w.glob('b*.log')); txt = logs[-1].read_text() if logs else ''
            m = re.search(r'Performance:\s+([0-9.]+)', txt); perf.append(float(m.group(1)) if m else float('nan'))
        res[k] = dict(per_run_ns_day=perf, aggregate_ns_day=sum(perf), ntomp=ntomp)
        print(f'{k} concurrent x {ntomp} threads: per run {[round(x) for x in perf]} ns/day, aggregate {sum(perf):.0f} ns/day')
    shutil.rmtree(tmp, ignore_errors=True)
    (BASE / 'bench_result.json').write_text(json.dumps(res, indent=1))

def finished(j):
    d = jdir(j); c = d / 'extend.cpt'
    if not c.exists(): return False
    t = cpt_time_ps(c); return t is not None and abs(t - j['until_ps']) < 1e-3

def archive(j):
    d = jdir(j); dst = OUT_ARCH / j['id']; dst.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in d.iterdir() if p.is_file() and (p.name.startswith('extend') or p.name in ('production.tpr', 'production.cpt', 'tpr_diff.txt'))])
    receipt = {}
    for p in files:
        part = dst / (p.name + '.partial'); shutil.copyfile(p, part)
        a, b = sha(p), sha(part)
        if a != b: part.unlink(); raise RuntimeError(f'sha mismatch on archive copy {p.name}')
        part.rename(dst / p.name); receipt[p.name] = {'bytes': p.stat().st_size, 'sha256': a}
    state = load_state(j)
    (dst / 'archive_receipt.json').write_text(json.dumps({'job': j['id'], 'archived': now(), 'files': receipt, 'state': state}, indent=1, ensure_ascii=False))
    save_state(j, phase='archived', archive=str(dst))

class Adopted:
    """An mdrun left running by a previous queue process (identified by its working directory)."""
    def __init__(self, pid): self.pid, self.returncode = pid, None
    def poll(self):
        try:
            st = Path(f'/proc/{self.pid}/stat').read_text().split(')')[-1].split()[0]
            if st != 'Z': return None
        except FileNotFoundError: pass
        self.returncode = 0; return 0
class _NoFile:
    def close(self): pass

def live_mdrun_in(d):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            cmd = (p / 'cmdline').read_bytes().split(b'\0')
            if len(cmd) > 1 and cmd[0].endswith(b'gmx') and cmd[1] == b'mdrun' and Path(os.readlink(p / 'cwd')) == d.resolve():
                return int(p.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError): continue
    return None

def run(args):
    ntomp = args.threads // args.slots
    pending = [j for j in jobs() if load_state(j).get('phase') in ('prepared', 'running', 'failed_retry')]
    if not pending: print('nothing to run (prepare first, or all done)'); return
    slots = {i: None for i in range(args.slots)}; archivers = []
    log = open(BASE / 'queue.log', 'a', buffering=1)
    # adopt mdrun processes that survived a restart of this queue process
    for j in [j for j in pending if load_state(j).get('phase') == 'running']:
        pid = live_mdrun_in(jdir(j)); free = [i for i in slots if slots[i] is None]
        if pid and free:
            slots[free[0]] = (j, Adopted(pid), _NoFile()); pending.remove(j)
            print(f'{now()} adopted running mdrun pid {pid} for {j["id"]} in slot {free[0]}', file=log)
    print(f'{now()} queue start: {len(pending)} pending jobs, {args.slots} slots x {ntomp} threads, inline archive={args.archive_inline}', file=log)
    while pending or any(slots.values()):
        for i, cur in list(slots.items()):
            if cur is None: continue
            j, p, fh = cur
            if p.poll() is None: continue
            fh.close()
            if p.returncode == 0 and finished(j):
                save_state(j, phase='completed', completed=now()); print(f'{now()} done {j["id"]}', file=log)
                if args.archive_inline:
                    def _arch(j=j):
                        try: archive(j); print(f'{now()} archived {j["id"]}', file=log)
                        except Exception as e: save_state(j, phase='completed_archive_failed', error=str(e)); print(f'{now()} archive FAILED {j["id"]}: {e}', file=log)
                    th = threading.Thread(target=_arch, daemon=False); th.start(); archivers.append(th)
            else:
                n = load_state(j).get('attempts', 0)
                save_state(j, phase='failed_retry' if n < 3 else 'failed', returncode=p.returncode)
                print(f'{now()} FAILED {j["id"]} rc={p.returncode} attempt {n}', file=log)
                if n < 3: pending.append(j)
            slots[i] = None
        for i in slots:
            if slots[i] is None and pending:
                j = pending.pop(0)
                if finished(j): save_state(j, phase='completed'); continue
                cmd = mdrun_cmd(j, i, ntomp, args.slots)
                fh = open(jdir(j) / 'mdrun.stdout', 'a')
                p = subprocess.Popen(cmd, cwd=jdir(j), stdout=fh, stderr=subprocess.STDOUT)
                st = load_state(j); save_state(j, phase='running', slot=i, started=now(), attempts=st.get('attempts', 0) + 1, command=' '.join(cmd))
                slots[i] = (j, p, fh); print(f'{now()} start {j["id"]} slot {i}', file=log)
        time.sleep(30)
    for th in archivers: th.join()
    print(f'{now()} queue finished', file=log)

def status(args):
    for j in jobs():
        s = load_state(j); d = jdir(j); t = None
        if (d / 'extend.cpt').exists(): t = cpt_time_ps(d / 'extend.cpt')
        prog = f'{(t or 100000)/1000:.1f}/{j["until_ps"]/1000:.0f} ns'
        print(f'{j["id"]:28s} {s.get("phase", "-"):26s} {prog}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('prepare')
    b = sp.add_parser('bench'); b.add_argument('--slots', type=int, default=2); b.add_argument('--threads', type=int, default=32)
    r = sp.add_parser('run'); r.add_argument('--slots', type=int, default=1); r.add_argument('--threads', type=int, default=16); r.add_argument('--archive-inline', action='store_true', help='legacy: copy to NAS from this process (default: ext_archive.py does it)')
    sp.add_parser('status')
    a = ap.parse_args(); {'prepare': prepare, 'bench': bench, 'run': run, 'status': status}[a.cmd](a)
