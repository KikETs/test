"""Retry the three oligomers whose wB97X/def2-SVP cation UKS did not converge in run_ip50.py
(Traj_920000, LT_04, Traj_910008). Same functional, basis, grid level 3, density fitting and conv_tol 1e-8 as run_ip50.py,
so the IPs are directly comparable. Only the SCF path is longer:
  stage 1: cation UKS started from the converged neutral density, DIIS with level shift 0.5, up to 500 cycles
  stage 2: if not converged, second-order (Newton) SCF from the stage-1 density, up to 200 cycles
  stage 3: if still not converged, damping 0.7 + level shift 1.0 for 300 cycles, then Newton again
Results go to ip3_retry.csv (ip50_results.csv is not modified).
Usage: python retry3.py geoms_dir ip50_results.csv ip3_retry.csv"""
import csv, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pyscf, cupy
from gpu4pyscf.dft import libxc as _gxc
_gxc.XC_CODES = {}; _gxc.XC_IDS = set()
from gpu4pyscf import dft

HARTREE_EV = 27.211386
XC, BASIS = 'wb97x', 'def2-svp'
geom_dir, old_path, out_path = sys.argv[1:4]
TARGETS = ['Traj_920000', 'LT_04', 'Traj_910008']
old = {r['slot_id']: r for r in csv.DictReader(open(old_path))}
fields = ['slot_id', 'bond_class', 'rep', 'natoms', 'nao', 'E_neutral_Ha', 'E_cation_Ha', 'IP_dft_eV', 'IP_xtb_eV',
          'conv_neutral', 'conv_cation', 'stage', 'cycles_note', 't_neutral_s', 't_cation_s', 'status', 'error']
done = set()
if os.path.exists(out_path):
    done = {r['slot_id'] for r in csv.DictReader(open(out_path)) if r['status'] == 'ok'}
new = not os.path.exists(out_path)
out = open(out_path, 'a', newline='')
w = csv.DictWriter(out, fieldnames=fields)
if new:
    w.writeheader(); out.flush()

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

def make(mol, spin):
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc=XC).density_fit()
    mf.grids.level = 3; mf.conv_tol = 1e-8
    return mf

def to_np(x):
    return x.get() if hasattr(x, 'get') else np.asarray(x)

for sid in TARGETS:
    if sid in done:
        continue
    r = old[sid]
    rec = {k: '' for k in fields}
    rec.update(slot_id=sid, bond_class=r['bond_class'], rep=r['rep'], IP_xtb_eV=r['IP_xtb_eV'])
    try:
        lines = open(os.path.join(geom_dir, sid + '.xyz')).read().splitlines()
        atom = '\n'.join(l for l in lines[2:] if l.strip())
        mol0 = pyscf.M(atom=atom, basis=BASIS, charge=0, spin=0, verbose=0)
        mol1 = pyscf.M(atom=atom, basis=BASIS, charge=1, spin=1, verbose=0)
        t = time.time()
        mf0 = make(mol0, 0); mf0.max_cycle = 200
        e0 = mf0.kernel(); c0 = bool(mf0.converged); t0 = time.time() - t
        log(sid, 'neutral', c0, f'{e0:.8f}', f'{t0:.0f}s', 'previous', r['E_neutral_Ha'])
        dm_n = to_np(mf0.make_rdm1())
        dm_guess = np.array([dm_n / 2, dm_n / 2])

        t = time.time(); stage = ''
        mf1 = make(mol1, 1); mf1.level_shift = 0.5; mf1.diis_space = 12; mf1.max_cycle = 500
        e1 = mf1.kernel(dm0=dm_guess); c1 = bool(mf1.converged); stage = '1:DIIS+LS0.5'
        log(sid, 'cation stage 1', c1, f'{e1:.8f}', f'{time.time() - t:.0f}s')
        if not c1:
            dm1 = mf1.make_rdm1()
            mfn = make(mol1, 1).newton(); mfn.max_cycle = 200
            e1 = mfn.kernel(dm0=dm1); c1 = bool(mfn.converged); stage = '2:Newton'
            log(sid, 'cation stage 2 (Newton)', c1, f'{e1:.8f}', f'{time.time() - t:.0f}s')
            if not c1:
                mfd = make(mol1, 1); mfd.damp = 0.7; mfd.level_shift = 1.0; mfd.max_cycle = 300; mfd.diis_start_cycle = 20
                e1 = mfd.kernel(dm0=mfn.make_rdm1())
                mfn2 = make(mol1, 1).newton(); mfn2.max_cycle = 300
                e1 = mfn2.kernel(dm0=mfd.make_rdm1()); c1 = bool(mfn2.converged); stage = '3:damp+Newton'
                log(sid, 'cation stage 3', c1, f'{e1:.8f}', f'{time.time() - t:.0f}s')
        t1 = time.time() - t
        rec.update(natoms=mol0.natm, nao=mol0.nao, E_neutral_Ha=f'{e0:.8f}', E_cation_Ha=f'{e1:.8f}',
                   IP_dft_eV=f'{(e1 - e0) * HARTREE_EV:.4f}', conv_neutral=c0, conv_cation=c1, stage=stage,
                   t_neutral_s=f'{t0:.1f}', t_cation_s=f'{t1:.1f}', status='ok' if (c0 and c1) else 'unconverged')
    except Exception as exc:
        import traceback; traceback.print_exc()
        rec.update(status='failed', error=repr(exc)[:200])
    w.writerow(rec); out.flush()
    log(sid, rec['status'], 'IP', rec['IP_dft_eV'], 'previous unconverged IP', r['IP_dft_eV'])
    cupy.get_default_memory_pool().free_all_blocks()
log('ALL DONE')
