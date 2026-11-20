import run_ip
from rdkit import Chem
for s in ['[*]CCO[*]', '[*]CNCC([*])=O', '[*]CC([*])=O', '[*]S[*]']:
    print(s, '->', Chem.MolToSmiles(Chem.RemoveHs(run_ip.trimer(s))))
