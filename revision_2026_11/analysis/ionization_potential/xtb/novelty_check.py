"""Item 9: are the simulated candidates new relative to the 6,270 training polymers and to PI1M?
Polymers are compared as cyclic dimers, so repeat units that differ only in their starting atom match."""
import csv, sys
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def cyclic_dimer(psmiles):
    try:
        m = Chem.MolFromSmiles(str(psmiles).replace('[*]', '*'))
        if m is None: return None
        stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
        if len(stars) != 2: return None
        combo = Chem.RWMol(Chem.CombineMols(m, m)); n = m.GetNumAtoms(); s1, s2 = stars
        nb = lambda idx, off: [x.GetIdx() for x in combo.GetAtomWithIdx(idx + off).GetNeighbors()][0]
        bt = lambda idx, off: combo.GetBondBetweenAtoms(idx + off, nb(idx, off)).GetBondType()
        pairs = [(nb(s2, 0), nb(s1, n), bt(s2, 0)), (nb(s2, n), nb(s1, 0), bt(s2, n))]
        for a, b, t in pairs: combo.AddBond(a, b, t)
        for idx in sorted([s1, s2, s1 + n, s2 + n], reverse=True): combo.RemoveAtom(idx)
        mol = combo.GetMol(); Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None

if __name__ == '__main__':
    cand_csv, train_csv, pi1m_csv = sys.argv[1:4]
    cands = list(csv.DictReader(open(cand_csv)))
    train = [r['PSMILES'] for r in csv.DictReader(open(train_csv))]
    pi1m = [r['SMILES'] for r in csv.DictReader(open(pi1m_csv))]
    with Pool(24) as p:
        ck = p.map(cyclic_dimer, [c['PSMILES'] for c in cands])
        tk = set(p.map(cyclic_dimer, train, chunksize=200))
        pk = set(p.map(cyclic_dimer, pi1m, chunksize=2000))
    tk.discard(None); pk.discard(None)
    print('train keys', len(tk), 'PI1M keys', len(pk), 'PI1M rows', len(pi1m))
    w = csv.writer(open('novelty_results.csv', 'w', newline=''))
    w.writerow(['slot_id', 'PSMILES', 'in_training', 'in_PI1M', 'parsed'])
    for c, k in zip(cands, ck):
        w.writerow([c['slot_id'], c['PSMILES'], k in tk if k else '', k in pk if k else '', k is not None])
    print('done')
