"""R2-2 / R3-4: one table of all simulated candidates (+ PEO) with MD transport, surrogate prediction,
Li transference proxy, synthetic accessibility, similarity to PEO and bond flags."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDConfig, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score')); import sascorer

HERE = Path(__file__).resolve().parent
A = pd.read_csv(HERE / 'polybert_ad_candidates.csv')
R = pd.concat([pd.read_csv(r'Y:\김영규\동역학 결과\iScience_P4_priority_20261021\postprocessing_20261107\replica_results.csv'),
               pd.read_csv(r'Y:\김영규\동역학 결과\non_P4_postprocessing_20261109\replica_results.csv')])
R = R[(R.method == 'fixed_10_50ns') & (R.association == 'baseline_O2_RDFmin') & (R.anion_marker == 'TFSI_N')]
R['slot_id'] = R.slot_id.astype(str)
D = R.groupby('slot_id').agg(D_Li=('D_Li_cm2s', 'mean'), D_TFSI=('D_anion_cm2s', 'mean'),
                             sigma=('sigma_cNE0_signed_S_cm', 'mean'), free_Li=('free_Li_fraction', 'mean'), n_pack=('packing', 'nunique'))
T = A[['study', 'group', 'slot_id', 'PSMILES', 'pred_log', 'd_emb', 'outside_emb']].merge(D, left_on='slot_id', right_index=True, how='left')
peo = D.loc['PEO_01']
T = pd.concat([T, pd.DataFrame([{'study': 'reference', 'group': 'PEO', 'slot_id': 'PEO_01', 'PSMILES': '[*]CCO[*]', **peo.to_dict()}])], ignore_index=True)
T['log_sigma'] = np.log10(T.sigma); T['t_Li_proxy'] = T.D_Li / (T.D_Li + T.D_TFSI)

def mol(s): return Chem.MolFromSmiles(str(s).replace('[*]', '*'))
def capped(s):  # endpoints -> hydrogen, for SA score of the repeat unit
    m = Chem.RWMol(mol(s))
    for a in [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0][::-1]: m.RemoveAtom(a)
    m = m.GetMol(); Chem.SanitizeMol(m); return m
pfp = AllChem.GetMorganFingerprintAsBitVect(mol('[*]CCO[*]'), 2, 2048)
FLAGS = {'O-O': '[OX2][OX2]', 'S-O': '[#16]-[OX2]', 'N-O': '[#7]-[OX2]', 'S-S': '[#16][#16]', 'N-N': '[#7]-[#7]',
         'thioether': '[CX4][SX2][CX4]', 'carbonyl': '[CX3]=[OX1]', 'ether': '[CX4][OX2][CX4]', 'acetal': '[OX2][CX4H2][OX2]'}
pat = {k: Chem.MolFromSmarts(v) for k, v in FLAGS.items()}
rows = []
for s in T.PSMILES:
    m = mol(s); c = capped(s)
    f = [k for k, p in pat.items() if m.HasSubstructMatch(p)]
    rows.append({'SA_score': sascorer.calculateScore(c), 'tanimoto_PEO': DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), pfp),
                 'heavy_atoms': c.GetNumHeavyAtoms(), 'flags': ','.join(f)})
T = pd.concat([T.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
T.to_csv(HERE / 'long_analysis' / 'candidate_table.csv', index=False)
pd.set_option('display.width', 250)
cols = ['group', 'slot_id', 'PSMILES', 'log_sigma', 'pred_log', 't_Li_proxy', 'free_Li', 'SA_score', 'tanimoto_PEO', 'outside_emb', 'flags']
print(T.sort_values('log_sigma', ascending=False)[cols].head(25).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
print('PEO', T[T.slot_id == 'PEO_01'][cols].to_string(index=False, float_format=lambda x: f'{x:.2f}'))
