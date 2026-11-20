"""Are two PSMILES the same polymer? Two repeat units that differ only by where the unit starts
(a cyclic shift) describe the same chain. Test: join two copies head-to-tail into a ring
(cyclic dimer) and compare canonical SMILES. Also checks the SELFIES-PSMILES round trip."""
import sys
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, sys.argv[2])            # selfies-psmiles source (original, untouched)
import selfies_psmiles as sfp

def cyclic_dimer(psmiles):
    m = Chem.MolFromSmiles(str(psmiles).replace('[*]', '*'))
    if m is None: return None
    stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2: return None
    combo = Chem.RWMol(Chem.CombineMols(m, m)); n = m.GetNumAtoms()
    s1, s2 = stars
    nb = lambda idx, off: [x.GetIdx() for x in combo.GetAtomWithIdx(idx + off).GetNeighbors()][0]
    # copy A tail (neighbor of s2) -> copy B head (neighbor of s1); copy B tail -> copy A head
    pairs = [(nb(s2, 0), nb(s1, n)), (nb(s2, n), nb(s1, 0))]
    bt = lambda idx, off: combo.GetBondBetweenAtoms(idx + off, nb(idx, off)).GetBondType()
    types = [bt(s2, 0), bt(s2, n)]
    for (a, b), t in zip(pairs, types):
        combo.AddBond(a, b, t)
    for idx in sorted([s1, s2, s1 + n, s2 + n], reverse=True):
        combo.RemoveAtom(idx)
    try:
        mol = combo.GetMol(); Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None

T = pd.read_csv(sys.argv[1])
res = []
for r in T.itertuples():
    a, c = cyclic_dimer(r.PSMILES), cyclic_dimer(r.canonical_psmiles)
    try:
        dec = sfp.decoder_psmiles(sfp.encoder_psmiles(r.canonical_psmiles.replace('[*]', '*'), strict=False), psmiles=True)
        d = cyclic_dimer(dec)
    except Exception:
        d = None
    res.append((a is not None and c is not None, a == c and a is not None, d == c and d is not None))
R = pd.DataFrame(res, columns=['parsed', 'canonical_same_polymer', 'selfies_roundtrip_same_polymer'])
print('rows', len(R)); print(R.sum().to_dict())
bad = T[~R.canonical_same_polymer.values][['PSMILES', 'canonical_psmiles']].head(8)
print(bad.to_string())
