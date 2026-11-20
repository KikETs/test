"""Item 3: were the generation-evaluation (Table 1) validity checks affected by the endpoint bug?
The generator outputs already carry both endpoints; the evaluation's round-trip filter re-encodes them
with SELFIES-PSMILES. Check that this round trip returns the same chemical graph for stored samples."""
import sys
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, sys.argv[2]); import selfies_psmiles as sfp

def key(s):
    m = Chem.MolFromSmiles(str(s).replace('[*]', '*'))
    return Chem.MolToSmiles(m) if m else None

G = pd.read_csv(sys.argv[1]); out = []
for st, g in G.groupby('set'):
    n = ok = two = 0
    for s in g.smiles:
        n += 1; k = key(s)
        if k is None: continue
        two += (Chem.MolFromSmiles(k).GetNumAtoms() > 0 and sum(a.GetAtomicNum() == 0 for a in Chem.MolFromSmiles(k).GetAtoms()) == 2)
        try:
            d = sfp.decoder_psmiles(sfp.encoder_psmiles(str(s).replace('[*]', '*'), strict=False), psmiles=True)
            ok += key(d) == k
        except Exception:
            pass
    out.append((st, n, two, ok))
print(pd.DataFrame(out, columns=['set', 'n', 'two_endpoints', 'roundtrip_same_graph']).to_string(index=False))
