"""wB97X/def2-SVP vertical IP of 50 candidate oligomers at their GFN2-xTB geometries (gpu4pyscf, RTX 5070 Ti, WSL).
Neutral RKS and cation UKS, density fitting, grid level 3, conv_tol 1e-8. Exchange-correlation values are evaluated
with the CPU libxc of PySCF because the GPU libxc GGA kernels crash on this GPU under WSL; integrals and J/K stay on
the GPU. Resumable: finished entries in ip50_results.csv are skipped. No time limit.
Usage: python run_ip50.py selection.csv geoms_dir results.csv"""
import csv, os, sys, time, warnings
warnings.filterwarnings('ignore')
import pyscf, cupy
from gpu4pyscf.dft import libxc as _gxc
_gxc.XC_CODES = {}; _gxc.XC_IDS = set()
from gpu4pyscf import dft

HARTREE_EV = 27.211386
XC, BASIS = 'wb97x', 'def2-svp'
sel_path, geom_dir, out_path = sys.argv[1:4]
rows = list(csv.DictReader(open(sel_path)))
rows.sort(key=lambda r: r['rep'] != 'True')          # representatives first
done = set()
if os.path.exists(out_path):
    done = {r['slot_id'] for r in csv.DictReader(open(out_path)) if r['status'] == 'ok'}
fields = ['slot_id', 'bond_class', 'rep', 'natoms', 'nao', 'E_neutral_Ha', 'E_cation_Ha', 'IP_dft_eV', 'IP_xtb_eV',
          'conv_neutral', 'conv_cation', 'retry_cation', 't_neutral_s', 't_cation_s', 'status', 'error']
new = not os.path.exists(out_path)
out = open(out_path, 'a', newline='')
w = csv.DictWriter(out, fieldnames=fields)
if new:
    w.writeheader(); out.flush()

def scf(atom, charge, spin, retry=False):
    mol = pyscf.M(atom=atom, basis=BASIS, charge=charge, spin=spin, verbose=0)
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc=XC).density_fit()
    mf.grids.level = 3; mf.conv_tol = 1e-8; mf.max_cycle = 100
    if retry:
        mf.level_shift = 0.3; mf.damp = 0.5; mf.max_cycle = 300
    cupy.cuda.Device().synchronize(); t = time.time()
    e = mf.kernel(); cupy.cuda.Device().synchronize()
    return e, bool(mf.converged), time.time() - t, mol

for r in rows:
    sid = r['slot_id']
    if sid in done:
        continue
    rec = {k: '' for k in fields}
    rec.update(slot_id=sid, bond_class=r['bond_class'], rep=r['rep'], IP_xtb_eV=r['IP_xtb'])
    try:
        lines = open(os.path.join(geom_dir, sid + '.xyz')).read().splitlines()
        atom = '\n'.join(l for l in lines[2:] if l.strip())
        e0, c0, t0, mol = scf(atom, 0, 0)
        e1, c1, t1, _ = scf(atom, 1, 1)
        retry = False
        if not c1:
            e1, c1, t1b, _ = scf(atom, 1, 1, retry=True); t1 += t1b; retry = True
        rec.update(natoms=mol.natm, nao=mol.nao, E_neutral_Ha=f'{e0:.8f}', E_cation_Ha=f'{e1:.8f}',
                   IP_dft_eV=f'{(e1 - e0) * HARTREE_EV:.4f}', conv_neutral=c0, conv_cation=c1, retry_cation=retry,
                   t_neutral_s=f'{t0:.1f}', t_cation_s=f'{t1:.1f}', status='ok' if (c0 and c1) else 'unconverged')
    except Exception as exc:
        rec.update(status='failed', error=repr(exc)[:200])
    w.writerow(rec); out.flush()
    print(time.strftime('%H:%M:%S'), sid, rec['status'], rec['IP_dft_eV'], rec['t_neutral_s'], rec['t_cation_s'], flush=True)
    cupy.get_default_memory_pool().free_all_blocks()
print('ALL DONE', flush=True)
