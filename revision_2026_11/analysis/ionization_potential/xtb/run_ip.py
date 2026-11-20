"""Vertical ionization potential (GFN2-xTB, --vipea) of H-capped trimers as a relative oxidation indicator.
Usage: python run_ip.py candidates.csv outdir nproc   (runs on the server, env 'xtb')"""
import csv, os, re, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
XTB = os.path.expanduser('~/anaconda3/envs/xtb/bin/xtb')
TARGET = 40  # heavy atoms per oligomer

def trimer(psmiles, n=3):
    unit = Chem.MolFromSmiles(psmiles.replace('[*]', '*'))
    stars = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    assert len(stars) == 2
    poly = Chem.RWMol(unit); tail = stars[1]
    for _ in range(n - 1):
        off = poly.GetNumAtoms(); poly = Chem.RWMol(Chem.CombineMols(poly, unit))
        head_new = stars[0] + off
        a = [x.GetIdx() for x in poly.GetAtomWithIdx(tail).GetNeighbors()][0]
        b = [x.GetIdx() for x in poly.GetAtomWithIdx(head_new).GetNeighbors()][0]
        bt = poly.GetBondBetweenAtoms(tail, a).GetBondType()
        poly.AddBond(a, b, bt)
        for i in sorted([tail, head_new], reverse=True): poly.RemoveAtom(i)
        # recompute indices of the new tail star (last unit's second star)
        st = [x.GetIdx() for x in poly.GetAtoms() if x.GetAtomicNum() == 0]
        tail = st[-1]
    for at in poly.GetAtoms():
        if at.GetAtomicNum() == 0: at.SetAtomicNum(1)
    m = poly.GetMol(); Chem.SanitizeMol(m)
    return Chem.AddHs(Chem.RemoveHs(m))

def job(args):
    name, psmiles, out = args
    d = Path(out) / name; d.mkdir(parents=True, exist_ok=True)
    try:
        # size-matched oligomer: about TARGET heavy atoms, at least a dimer, so that IPs are comparable
        unit_heavy = sum(a.GetAtomicNum() > 1 for a in Chem.MolFromSmiles(psmiles.replace('[*]', '*')).GetAtoms())
        n = max(2, round(TARGET / max(unit_heavy, 1)))
        m = trimer(psmiles, n)
        cids = list(AllChem.EmbedMultipleConfs(m, numConfs=10, randomSeed=20261118))
        if not cids:
            cids = list(AllChem.EmbedMultipleConfs(m, numConfs=10, randomSeed=20261118, useRandomCoords=True, maxAttempts=200))
        res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        best = min(range(len(res)), key=lambda i: res[i][1])
        Chem.MolToXYZFile(m, str(d / 'start.xyz'), confId=cids[best])
        (d / 'oligomer.txt').write_text(f'{n}\t{m.GetNumHeavyAtoms()}\t{Chem.MolToSmiles(Chem.RemoveHs(m))}\n')
        env = dict(os.environ, OMP_NUM_THREADS='1', OMP_STACKSIZE='1G')
        r1 = subprocess.run([XTB, 'start.xyz', '--gfn', '2', '--opt', 'normal'], cwd=d, env=env, capture_output=True, text=True)
        (d / 'opt.out').write_text(r1.stdout)
        r2 = subprocess.run([XTB, 'xtbopt.xyz', '--gfn', '2', '--vipea'], cwd=d, env=env, capture_output=True, text=True)
        (d / 'vipea.out').write_text(r2.stdout)
        ip = re.search(r'delta SCC IP \(eV\):\s*([-\d.]+)', r2.stdout)
        ea = re.search(r'delta SCC EA \(eV\):\s*([-\d.]+)', r2.stdout)
        gap = re.findall(r'HOMO-LUMO GAP\s+([-\d.]+)\s+eV', r1.stdout)
        return name, psmiles, m.GetNumHeavyAtoms(), ip and float(ip.group(1)), ea and float(ea.group(1)), gap and float(gap[-1]), ''
    except Exception as e:
        return name, psmiles, None, None, None, None, repr(e)[:200]

if __name__ == '__main__':
    src, out, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows = list(csv.DictReader(open(src)))
    with ProcessPoolExecutor(nproc) as ex:
        results = list(ex.map(job, [(r['slot_id'], r['PSMILES'], out) for r in rows]))
    with open(Path(out) / 'ip_results.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['slot_id', 'PSMILES', 'trimer_heavy_atoms', 'IP_eV', 'EA_eV', 'gap_eV', 'error'])
        w.writerows(results)
    print('done', sum(r[3] is not None for r in results), 'of', len(results))
