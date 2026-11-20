"""Theme B (R3-1, R4-5): equal-budget comparison of LT / TT / unconditional / library arms.
Conductivity per arm plus a structural-diversity check (Morgan fingerprints) from the run inputs."""
import json, re
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kruskal

P4 = Path(r'Y:\김영규\동역학 결과\iScience_P4_priority_20261021')
OUT = Path(__file__).resolve().parent / 'long_analysis'
C = pd.read_csv(P4 / 'postprocessing_20261107' / 'candidate_results.csv')
C = C[(C.method == 'fixed_10_50ns') & (C.association == 'baseline_O2_RDFmin') & (C.anion_marker == 'TFSI_N')].copy()
C['log'] = np.log10(C.mean_signed_S_cm)
PEO = 1.33e-3  # PEO_01 three-packing mean, 100 ns, same estimator (MD report table)

# repeat-unit strings from the run inputs
def smiles_for(slot):
    for f in [P4 / 'md_results' / slot / 'packing_01' / 'job.json', P4 / 'md_results' / slot / 'packing_01' / 'prepared.json']:
        if f.exists():
            t = json.loads(f.read_text(encoding='utf-8'))
            for k in ['PSMILES', 'psmiles', 'smiles', 'SMILES']:
                v = t.get(k) or (t.get('candidate') or {}).get(k) if isinstance(t, dict) else None
                if v: return v
            m = re.search(r'"(?:p?smiles|SMILES|canonical_psmiles)"\s*:\s*"([^"]+)"', f.read_text(encoding='utf-8'))
            if m: return m.group(1)
    return None
C['smiles'] = C.slot_id.map(smiles_for)

rows = []
for arm, g in C.groupby('arm', sort=False):
    rows.append({'arm': arm, 'n': len(g), 'median_log': g.log.median(), 'sd_log': g.log.std(ddof=1),
                 'min_log': g.log.min(), 'max_log': g.log.max(), 'above_1e-4': int((g.mean_signed_S_cm >= 1e-4).sum()),
                 'above_PEO': int((g.mean_signed_S_cm > PEO).sum())})
S = pd.DataFrame(rows)
print(S.to_string(float_format=lambda x: f'{x:.2f}'))
print('Kruskal all arms p =', kruskal(*[g.log for _, g in C.groupby('arm')]).pvalue)
print('Kruskal without LT p =', kruskal(*[g.log for a, g in C.groupby('arm') if a != 'LT']).pvalue)

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    def fp(s):
        m = Chem.MolFromSmiles(s.replace('*', '[*]') if '[*]' not in s else s)
        return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None
    peo = fp('[*]CCO[*]')
    div = []
    for arm, g in C.groupby('arm', sort=False):
        fps = [fp(s) for s in g.smiles if isinstance(s, str)]
        fps = [f for f in fps if f is not None]
        pair = [DataStructs.TanimotoSimilarity(a, b) for a, b in combinations(fps, 2)]
        div.append({'arm': arm, 'n_fp': len(fps), 'mean_pairwise_tanimoto': np.mean(pair) if pair else np.nan,
                    'mean_tanimoto_to_PEO': np.mean([DataStructs.TanimotoSimilarity(f, peo) for f in fps]) if fps else np.nan})
    D = pd.DataFrame(div); print(D.to_string(float_format=lambda x: f'{x:.2f}'))
    S = S.merge(D, on='arm')
except Exception as e:
    print('fingerprint step skipped:', e)
print(C[['arm', 'slot_id', 'log', 'smiles']].to_string(float_format=lambda x: f'{x:.2f}'))
S.to_csv(OUT / 'budget_arm_summary.csv', index=False)
C[['arm', 'slot_id', 'mean_signed_S_cm', 'log', 'smiles']].to_csv(OUT / 'budget_candidates.csv', index=False)
