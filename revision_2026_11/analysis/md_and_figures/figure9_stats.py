"""Figure 9 (revised) statistics: 60 original candidates, three independent packings x 100 ns, static cNE0
fixed 10-50 ns (candidate_level_summary.csv from analyze.py). Candidate value = arithmetic mean over packings,
as in the submitted Figure 9. Mirrors the submitted Results text: group medians, within-pool contrasts with
Cliff's delta, surrogate-MD mean |dlog| and median prediction/MD ratio (overall and by group)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
C = pd.read_csv(HERE / 'candidate_level_summary.csv')
U = C[C.study == 'uniform'].copy()
assert len(U) == 60 and (U.n == 3).all(), (len(U), U.n.value_counts())
U['y'] = np.log10(U.cNE0); U['p'] = np.log10(U.pred)
G = ['TT-top', 'TT-middle', 'TT-bottom', 'LT-top', 'LT-middle', 'LT-bottom']
def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (np.sign(a[:, None] - b[None, :])).mean()
med = U.groupby('group').y.median()
print('group medians:', {g: round(med[g], 3) for g in G})
print('group means  :', {g: round(U[U.group == g].y.mean(), 3) for g in G})
for pool in ['TT', 'LT']:
    for a, b in [('top', 'middle'), ('top', 'bottom'), ('middle', 'bottom')]:
        A = U[U.group == f'{pool}-{a}'].y; B = U[U.group == f'{pool}-{b}'].y
        print(f'{pool}-{a} vs {pool}-{b}: dmedian {A.median() - B.median():.3f}  delta {cliff(A, B):.3f}  MWU p {mannwhitneyu(A, B).pvalue:.3g}')
A = U[U.group == 'TT-top'].y; B = U[U.group == 'LT-top'].y
print('TT-top vs LT-top: dmedian %.3f delta %.3f p %.3g' % (A.median() - B.median(), cliff(A, B), mannwhitneyu(A, B).pvalue))
top = U.loc[U.y.idxmax()]; print('highest:', top.slot_id, top.group, '%.3g S/cm' % top.cNE0, 'log %.2f' % top.y)
d = U.p - U.y
print('overall mean |dlog| %.3f, median pred/MD ratio %.3f' % (d.abs().mean(), 10 ** d.median()))
for g in G:
    s = U[U.group == g]; dd = s.p - s.y
    print('  %-9s mean|dlog| %.3f  median ratio %.3f  mean dlog %+.3f' % (g, dd.abs().mean(), 10 ** dd.median(), dd.mean()))
print('ranges:', U.y.min().round(2), U.y.max().round(2))
U[['slot_id', 'group', 'cNE0', 'cNE0_sd', 'y', 'l_cNE0_sd', 'p']].to_csv(HERE / 'figures' / 'figure9_revised_values.csv', index=False)
