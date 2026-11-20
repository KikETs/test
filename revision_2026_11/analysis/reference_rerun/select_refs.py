"""Select 26 reference polymers for the protocol re-run: all 9 top, all 8 bottom, and 9 middle-stratified
polymers evenly spaced in the original HTP-MD conductivity (deterministic: nearest to 9 log-spaced quantiles)."""
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path(r'D:\고분자논문\f9\MY_PAPER_RELATED\gromacs_eval_pred_conductivity\reproducibility\static_cne0_release\data\reference\reference_completed_manifest_108.csv')
OUT = Path(__file__).resolve().parent
M = pd.read_csv(SRC)
ids50 = set(pd.read_csv(OUT.parent / 'long_analysis' / 'htpmd_50ns_trajectory_ids.csv').trajectory_id)
M['label_ns'] = np.where(M['Trajectory ID'].isin(ids50), 50, 5)
top = M[M.sample_group == 'top']; bot = M[M.sample_group == 'bottom']
mid = M[M.sample_group.str.startswith('middle')].copy(); mid['lx'] = np.log10(mid.CONDUCTIVITY)
targets = np.quantile(mid.lx, np.linspace(0.05, 0.95, 9))
pick = []
for t in targets:
    cand = mid[~mid['Trajectory ID'].isin(pick)]
    pick.append(int(cand.iloc[(cand.lx - t).abs().argsort().iloc[0]]['Trajectory ID']))
S = pd.concat([top, bot, mid[mid['Trajectory ID'].isin(pick)].drop(columns='lx')], ignore_index=True)
S['sample_group'] = S.sample_group.str.replace('middle_stratified', 'middle')
print(S.groupby('sample_group').size().to_dict(), 'total', len(S))
print(S[['Trajectory ID', 'sample_group', 'CONDUCTIVITY', 'label_ns', 'Degree of Polymerization', 'Molality', 'Density']].to_string(index=False))
S.drop(columns='label_ns').to_csv(OUT / 'reference_rerun_manifest_26.csv', index=False)
