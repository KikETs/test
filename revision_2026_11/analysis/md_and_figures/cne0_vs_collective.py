"""R4-4: does static cNE0 agree with collective (Einstein-Helfand) conductivity across coordination
regimes? Reads per-packing transport_fits.csv / conductivity_by_definition.csv from the NAS results."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOTS = [r'Y:\김영규\동역학 결과\iScience_P4_priority_20261021\postprocessing_20261107\results',
         r'Y:\김영규\동역학 결과\non_P4_postprocessing_20261109\results']
M = 'fixed_10_50ns'
rows = []
for root in ROOTS:
    for tf in glob.glob(root + r'\**\packing_0*\transport_fits.csv', recursive=True):
        d = Path(tf).parent
        F = pd.read_csv(tf); C = pd.read_csv(d / 'conductivity_by_definition.csv')
        col = F[(F.species == 'collective') & (F.method == M) & (F.kind == 'full')]
        c = C[(C.method == M) & (C.association == 'baseline_O2_RDFmin') & (C.anion_marker == 'TFSI_N')]
        if len(col) != 1 or len(c) != 1: continue
        rows.append({'system': d.parent.name, 'packing': d.name, 'collective': float(col.sigma_signed_S_cm.iloc[0]),
                     'cNE0': float(c.sigma_cNE0_signed_S_cm.iloc[0]), 'free_Li': float(c.free_Li_fraction.iloc[0]),
                     'D_Li': float(c.D_Li_cm2s.iloc[0])})
R = pd.DataFrame(rows); print('packings', len(R), 'systems', R.system.nunique())
S = R.groupby('system').agg(collective=('collective', 'mean'), cNE0=('cNE0', 'mean'), free_Li=('free_Li', 'mean'), D_Li=('D_Li', 'mean'))
S = S[(S.collective > 0) & (S.cNE0 > 0)]
S['log_ratio'] = np.log10(S.collective / S.cNE0)
res = {'systems': len(S), 'spearman_collective_cNE0': spearmanr(S.collective, S.cNE0).correlation,
       'median_ratio': float(10 ** S.log_ratio.median()), 'iqr_log_ratio': S.log_ratio.quantile([.25, .75]).round(3).tolist(),
       'spearman_logratio_vs_freeLi': spearmanr(S.log_ratio, S.free_Li).correlation,
       'negative_packings': int((R.collective <= 0).sum())}
paired = S[S.free_Li < 0.5]; dis = S[S.free_Li >= 0.5]
res['median_ratio_freeLi_lt_0.5'] = (len(paired), float(10 ** paired.log_ratio.median()) if len(paired) else None)
res['median_ratio_freeLi_ge_0.5'] = (len(dis), float(10 ** dis.log_ratio.median()))
for s in ['Traj_920003', 'LT_03']:
    if s in S.index: res[f'{s}_ratio'] = float(10 ** S.loc[s, 'log_ratio'])
print(json.dumps(res, indent=1))
Path('long_analysis').mkdir(exist_ok=True); Path('long_analysis/cne0_vs_collective.json').write_text(json.dumps(res, indent=1))
S.to_csv('long_analysis/cne0_vs_collective_systems.csv')
