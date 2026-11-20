"""R2-5 / R3-5: how the protocol change (LAMMPS/PCFF+ HTP-MD -> GROMACS/GAFF2 static cNE0) moves the
108 completed reference systems. Read-only on the static_cne0_release data; writes long_analysis/reference_rank_*."""
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau

SRC = Path(r'D:\고분자논문\f9\MY_PAPER_RELATED\gromacs_eval_pred_conductivity\reproducibility\static_cne0_release\data\reference\reference_static_cNE0_reassessment_108.csv')
OUT = Path(__file__).resolve().parent / 'long_analysis'
R = pd.read_csv(SRC)
R['x'] = np.log10(R.selection_reference_conductivity_S_cm)   # original HTP-MD (LAMMPS/PCFF+)
R['y'] = np.log10(R.sigma_static_cNE0_S_cm)                    # GROMACS/GAFF2 static cNE0
R['d'] = R.y - R.x
assert len(R) == 108 and R.x.notna().all() and R.y.notna().all()
res = {}
res['n_by_group'] = R.sample_group.value_counts().to_dict()
res['spearman_all'] = spearmanr(R.x, R.y).correlation
res['kendall_all'] = kendalltau(R.x, R.y).correlation
mid = R[R.sample_group == 'middle_stratified']
res['spearman_middle'] = spearmanr(mid.x, mid.y).correlation
res['x_range_middle_log'] = (mid.x.min(), mid.x.max())
res['offset_median_by_group'] = R.groupby('sample_group').d.median().round(3).to_dict()
res['offset_iqr_middle'] = tuple(mid.d.quantile([.25, .75]).round(3))
# offset vs HTP-MD value: does GROMACS compress the scale?
res['slope_y_on_x'] = np.polyfit(R.x, R.y, 1)[0]
res['spearman_offset_vs_x'] = spearmanr(R.x, R.d).correlation

# top/bottom: the 9 top and 8 bottom strata are the HTP-MD extremes
for g in ['top', 'bottom']:
    k = (R.sample_group == g).sum()
    sel = R.nlargest(k, 'y') if g == 'top' else R.nsmallest(k, 'y')
    res[f'{g}_k'] = k
    res[f'{g}_recovered_by_gromacs'] = int((sel.sample_group == g).sum())
    res[f'{g}_gromacs_rank_of_htpmd_{g}'] = sorted(R.y.rank(ascending=(g == 'bottom')).loc[R.sample_group == g].astype(int).tolist())

# top decile overall (11 of 108) by each protocol
for k in [11, 22]:
    tx = set(R.nlargest(k, 'x').index); ty = set(R.nlargest(k, 'y').index)
    res[f'top{k}_overlap'] = len(tx & ty)

# pairwise order flips as a function of the HTP-MD separation
rows = []
for i, j in combinations(R.index, 2):
    dx = R.x[i] - R.x[j]; dy = R.y[i] - R.y[j]
    if dx == 0: continue
    rows.append((abs(dx), np.sign(dx) != np.sign(dy)))
P = pd.DataFrame(rows, columns=['sep', 'flip'])
bins = [0, 0.25, 0.5, 1.0, 2.0, 10]
P['bin'] = pd.cut(P.sep, bins)
res['flip_by_separation'] = P.groupby('bin', observed=True).flip.agg(['mean', 'size']).round(3).reset_index().astype(str).values.tolist()
res['flip_all'] = P.flip.mean()

# threshold classification at the success threshold 1e-4 S/cm (log -4)
thr = -4.0
cx, cy = R.x >= thr, R.y >= thr
res['thr_both_above'] = int((cx & cy).sum()); res['thr_htpmd_only'] = int((cx & ~cy).sum())
res['thr_gromacs_only'] = int((~cx & cy).sum()); res['thr_both_below'] = int((~cx & ~cy).sum())

for k, v in res.items():
    print(f'{k}: {v}')
OUT.mkdir(exist_ok=True)
pd.Series({k: str(v) for k, v in res.items()}).to_csv(OUT / 'reference_rank_summary.csv', header=['value'])
R[['trajectory_id', 'sample_group', 'x', 'y', 'd']].to_csv(OUT / 'reference_rank_values.csv', index=False)
