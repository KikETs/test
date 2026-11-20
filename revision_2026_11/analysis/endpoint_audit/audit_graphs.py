"""Graph-fidelity audit of a built endpoint corpus: does canonical_target_psmiles (what the model
is trained to reconstruct) describe the same chemical graph as canonical_psmiles (the input)?"""
import json, sys
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def key(s):
    m = Chem.MolFromSmiles(str(s).replace('[*]', '*'))
    return Chem.MolToSmiles(m) if m else None

d = Path(sys.argv[1]); out = {}
for split in ['train', 'valid', 'test']:
    rows = [json.loads(l) for l in (d / f'{split}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(rows); interior = same = parse_fail = 0
    for r in rows:
        a, b = r['endpoint_pair']; L = r['base_token_len']
        if b < L: interior += 1
        ki, kt = key(r['canonical_psmiles']), key(r['canonical_target_psmiles'])
        if ki is None or kt is None: parse_fail += 1
        elif ki == kt: same += 1
    out[split] = {'n': n, 'second_endpoint_interior': interior, 'graph_identical': same,
                  'graph_changed': n - same - parse_fail, 'rdkit_parse_failed': parse_fail}
tot = {k: sum(v[k] for v in out.values()) for k in out['train']}
out['all'] = tot
print(json.dumps(out, indent=1))
(d / 'graph_audit.json').write_text(json.dumps(out, indent=1))
