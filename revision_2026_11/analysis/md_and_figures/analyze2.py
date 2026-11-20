import pandas as pd, numpy as np, os, json
from scipy import stats
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
pd.set_option('display.float_format', lambda v: f'{v:.4g}')
OUT = os.path.dirname(os.path.abspath(__file__))
U = pd.read_pickle(os.path.join(OUT, 'U.pkl')); A = pd.read_pickle(os.path.join(OUT, 'A.pkl')); B = pd.read_pickle(os.path.join(OUT, 'B.pkl')); P = pd.read_pickle(os.path.join(OUT, 'P.pkl'))
old = {920003: 3.602e-3, 910000: 2.102e-3, 910001: 1.730e-3, 920007: 1.690e-3, 910002: 1.470e-3}
print('old 50 ns top5 vs new:')
for k, v in old.items():
    r = U[U.tid == k].iloc[0]; print(k, r.group, f'old {v:.3g} new {r.cNE0:.3g} ratio {r.cNE0 / v:.2f}')
oldmed = {'TT-top': -3.100, 'TT-middle': -3.500, 'TT-bottom': -3.556, 'LT-top': -3.158, 'LT-middle': -4.638, 'LT-bottom': -5.234}
print('group median shift new-old:', {g: round(U[U.group == g].l_cNE0.median() - v, 3) for g, v in oldmed.items()})
print('new top-5 legacy:', U.nlargest(5, 'cNE0')[['tid', 'group', 'cNE0']].values.tolist())

# packing_01 0-50 full-window proxy is not available; check packing-1 vs others for continuation types handled earlier.
import re
m4 = json.load(open(r"Y:\김영규\동역학 결과\iScience_P4_priority_20261021\postprocessing_20261107\source_metadata\campaign_manifest.json", encoding='utf-8'))
s4 = {j['slot_id']: (j['PSMILES'], j['periodic_key'], j['dp']) for j in m4['jobs']}
A['PSMILES'] = A.slot_id.map(lambda s: s4[s][0]); A['dp'] = A.slot_id.map(lambda s: s4[s][2])
pats = {'O-O': r'OO', 'N-O': r'NO|ON', 'S-O': r'SO|OS', 'S-S': r'SS', 'C=O': r'=O'}
def flags(ps):
    s = ps.replace('[*]', '')
    out = [k for k, p in pats.items() if re.search(p, s)]
    heavy = len(re.findall(r'Cl|Br|[CNOSFP]', s))
    return ','.join(out), heavy
A[['flags', 'heavy']] = A.PSMILES.apply(lambda s: pd.Series(flags(s)))
B[['flags', 'heavy']] = B.PSMILES.apply(lambda s: pd.Series(flags(s)))
print(A.sort_values(['group', 'cNE0'], ascending=[True, False])[['group', 'slot_id', 'PSMILES', 'heavy', 'dp', 'flags', 'cNE0', 'freeLi', 'DLi']].to_string())
# post-hoc stability flag sensitivity: exclude O-O, S-O
ok = ~A['flags'].str.contains('O-O|S-O')
print('\nyield >=1e-4 after excluding O-O/S-O (post hoc):', A[ok].groupby('group').apply(lambda s: f"{int((s.cNE0 >= 1e-4).sum())}/{len(s)}").to_dict())
print('yield >= PEO after exclusion:', A[ok].groupby('group').apply(lambda s: f"{int((s.cNE0 >= 1.327e-3).sum())}/{len(s)}").to_dict())
# P5 free Li vs target
print('\nP5 freeLi median by target:', B.groupby('group').freeLi.median().to_dict())
print('P5 flags:'); print(B[['group', 'slot_id', 'flags', 'heavy', 'cNE0']].to_string())
# mechanistic: across all 105 candidates, log cNE0 vs freeLi and log DLi
allc = pd.concat([U.assign(study='uniform'), A.assign(study='P4'), B.assign(study='P5')])
allc = allc[allc.cNE0 > 0]
print('\nSpearman logcNE0 vs freeLi:', stats.spearmanr(allc.freeLi, allc.l_cNE0)[0], ' vs log DLi:', stats.spearmanr(np.log10(allc.DLi), allc.l_cNE0)[0])
# carbonyl short-repeat class (high DLi, low freeLi) vs ether class
allc['class'] = np.where((allc.freeLi < 0.7) & (allc.cNE0 > 5e-4), 'high-D/low-free', np.where(allc.freeLi >= 0.85, 'dissociated', 'other'))
print(allc.groupby('class').agg(n=('cNE0', 'size'), med_cNE0=('cNE0', 'median'), med_DLi=('DLi', 'median'), med_free=('freeLi', 'median')))
print(allc[allc['class'] == 'high-D/low-free'][['study', 'slot_id', 'group', 'cNE0', 'freeLi', 'DLi']])
# save candidate table
cols = ['study', 'group', 'slot_id', 'n', 'cNE0', 'cNE0_sd', 'l_cNE0', 'l_cNE0_sd', 'coll', 'coll_sd', 'NE', 'cNE0_full100', 'DLi', 'freeLi', 'rdfmin', 'target']
allc2 = pd.concat([U.assign(study='uniform'), A.assign(study='P4'), B.assign(study='P5'), pd.read_pickle(os.path.join(OUT, 'agg.pkl')).query("study=='PEO'")])
allc2[[c for c in cols + ['pred', 'PSMILES', 'flags', 'heavy'] if c in allc2.columns]].to_csv(os.path.join(OUT, 'candidate_level_summary.csv'), index=False, encoding='utf-8-sig')

