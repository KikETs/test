"""Item 13: Li transference number including ion pairing, with the cluster Nernst-Einstein definition used for
the HTP-MD labels (htpmd_polymer.compute_conductivity, tn = sum i(i-j) a_ij D / sum (i-j)^2 a_ij D, D = D_Li for
positive clusters and D_TFSI for negative ones). Lab-frame collective partials are not used because their
cation-anion cross term depends on the reference frame."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOTS = [r'Y:\김영규\동역학 결과\iScience_P4_priority_20261021\postprocessing_20261107\results',
         r'Y:\김영규\동역학 결과\non_P4_postprocessing_20261109\results']
M = 'fixed_10_50ns'
rows = []
for root in ROOTS:
    for f in glob.glob(root + r'\**\packing_0*\cluster_populations.npz', recursive=True):
        d = Path(f).parent; z = np.load(f)
        names = list(z['names']); pop = z['populations'][names.index('baseline_O2_RDFmin')]
        C = pd.read_csv(d / 'conductivity_by_definition.csv')
        c = C[(C.method == M) & (C.association == 'baseline_O2_RDFmin') & (C.anion_marker == 'TFSI_N')]
        if len(c) != 1: continue
        dli, dan = float(c.D_Li_cm2s.iloc[0]), float(c.D_anion_cm2s.iloc[0])
        i, j = np.meshgrid(np.arange(pop.shape[0]), np.arange(pop.shape[1]), indexing='ij')
        q = i - j; D = np.where(q > 0, dli, np.where(q < 0, dan, 0.0))
        num = (i * q * pop * D).sum(); den = (q ** 2 * pop * D).sum()
        rows.append({'slot_id': d.parent.name, 'packing': d.name, 't_cNE': num / den if den > 0 else np.nan,
                     't_self': dli / (dli + dan)})
R = pd.DataFrame(rows)
S = R.groupby('slot_id').agg(t_cNE=('t_cNE', 'mean'), t_cNE_sd=('t_cNE', 'std'), t_self=('t_self', 'mean'), n=('packing', 'size'))
T = pd.read_csv('long_analysis/candidate_table.csv')
T = T.drop(columns=[c for c in ['t_cNE', 't_cNE_sd'] if c in T]).merge(S[['t_cNE', 't_cNE_sd']], left_on='slot_id', right_index=True, how='left')
T.to_csv('long_analysis/candidate_table.csv', index=False)
print('packings', len(R), 'systems', len(S))
print('rho(t_cNE, t_self)', round(spearmanr(T.t_cNE, T.t_Li_proxy, nan_policy='omit').correlation, 3),
      'rho(t_cNE, log_sigma)', round(spearmanr(T.t_cNE, T.log_sigma, nan_policy='omit').correlation, 3))
hm = (T.free_Li < 0.7) & (T.sigma > 5e-4)
print('decoupled class t_cNE', T[hm][['slot_id', 't_cNE', 't_Li_proxy']].round(2).to_string(index=False))
print('class medians: decoupled', round(T[hm].t_cNE.median(), 2), ' others', round(T[~hm].t_cNE.median(), 2))
reps = ['PEO_01', 'P5_T05_04', 'TT_06', 'Traj_910001', 'Traj_920003', 'LT_03', 'Traj_920007', 'library_06', 'unconditional_06', 'unconditional_05']
print(T.set_index('slot_id').loc[reps][['log_sigma', 't_Li_proxy', 't_cNE', 't_cNE_sd', 'free_Li']].round(2).to_string())
print('negative t_cNE systems', int((T.t_cNE < 0).sum()))
