"""Reference re-run, protocol (b): the original reference production settings (2 fs, Nose-Hoover tau_T 2 ps,
LINCS 3/8, 50 ns, 1 ps output; copied from the archived Traj_13430 production.mdp), started from the same nvt2
end state that protocol (a) uses. Polls runs/ and processes polymers one at a time as their nvt2 finishes,
on cores 16-27 so it can share the GPU with the pipeline's protocol (a) run on cores 0-15.
Resumable: an interrupted run continues from its checkpoint.  Run: python run_oldstyle.py"""
import json, subprocess, time
from datetime import datetime
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent
GMX = '/usr/local/gromacs/bin/gmx'
MDP = """integrator               = md
dt                       = 0.002000
cutoff-scheme            = Verlet
nstlist                  = 20
coulombtype              = PME
rcoulomb                 = 1.0
vdwtype                  = Cut-off
rvdw                     = 1.0
DispCorr                 = EnerPres
fourierspacing           = 0.14
pbc                      = xyz
constraints              = h-bonds
constraint-algorithm     = lincs
lincs_iter               = 3
lincs_order              = 8
lincs-warnangle          = 30
tcoupl                   = nose-hoover
tc-grps                  = System
tau-t                    = 2.00
nstxout-compressed       = 500
nstvout                  = 0
nstenergy                = 10000
gen-vel                  = no
nsteps                   = 25000000
ref-t                    = 353.0
pcoupl                   = no
nstxout                  = 0
tinit                    = 0
continuation             = yes
"""
LOG = W / 'oldstyle_queue.log'

def log(msg):
    with open(LOG, 'a') as f:
        f.write(f'{datetime.now().isoformat(timespec="seconds")} {msg}\n')

def done(d):
    return (d / 'prod_old.gro').exists()

def run(tid):
    r = W / 'runs' / f'Traj_{tid}'; nv = r / 'md' / 'nvt2'; d = r / 'oldstyle'; d.mkdir(exist_ok=True)
    if not (d / 'prod_old.tpr').exists():
        (d / 'prod_old.mdp').write_text(MDP)
        g = subprocess.run([GMX, 'grompp', '-f', 'prod_old.mdp', '-c', str(nv / 'nvt2.gro'), '-t', str(nv / 'nvt2.cpt'),
                            '-p', str(r / 'topology' / 'topol.top'), '-o', 'prod_old.tpr', '-po', 'mdout.mdp', '-maxwarn', '0'],
                           cwd=d, capture_output=True, text=True)
        (d / 'grompp.log').write_text(g.stdout + g.stderr)
        if g.returncode != 0:
            log(f'Traj_{tid} grompp FAILED (see oldstyle/grompp.log)'); return False
    cmd = [GMX, 'mdrun', '-s', 'prod_old.tpr', '-deffnm', 'prod_old', '-ntmpi', '1', '-ntomp', '12', '-pin', 'on',
           '-pinoffset', '16', '-cpt', '5', '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'cpu', '-update', 'cpu', '-gpu_id', '0']
    if (d / 'prod_old.cpt').exists():
        cmd += ['-cpi', 'prod_old.cpt']
    log(f'Traj_{tid} start'); t0 = time.time()
    m = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
    (d / 'mdrun_stdout.log').write_text(m.stdout + m.stderr)
    ok = m.returncode == 0 and done(d)
    log(f'Traj_{tid} {"done" if ok else "FAILED rc=%d" % m.returncode} in {(time.time() - t0) / 3600:.2f} h')
    return ok

if __name__ == '__main__':
    ids = pd.read_csv(W / 'results' / 'reference_rerun_manifest_26.csv')['Trajectory ID'].astype(int).tolist()
    failed = set()
    log(f'queue start: {len(ids)} polymers')
    while True:
        pending = [t for t in ids if t not in failed and not done(W / 'runs' / f'Traj_{t}' / 'oldstyle')]
        if not pending:
            break
        ready = [t for t in pending if (W / 'runs' / f'Traj_{t}' / 'md' / 'nvt2' / 'nvt2.cpt').exists()]
        if not ready:
            build_alive = subprocess.run(['pgrep', '-f', 'run_build.py'], capture_output=True).returncode == 0
            if not build_alive:
                log(f'build finished; {len(pending)} polymers never reached nvt2: {pending}'); break
            time.sleep(120); continue
        if not run(ready[0]):
            failed.add(ready[0])
    (W / 'results' / 'oldstyle_status.json').write_text(json.dumps({'failed': sorted(failed), 'finished': datetime.now().isoformat()}))
    log(f'queue end; failed={sorted(failed)}')
