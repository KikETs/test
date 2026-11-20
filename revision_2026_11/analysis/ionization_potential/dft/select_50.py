"""Select 50 candidate oligomers for wB97X vertical-IP checks of the GFN2-xTB values (2026-11-18).
Rule: the 10 representatives of the candidate table (common answer G, incl. PEO) are always included; the rest
are drawn at random within bond class (seed 20261118) to quotas carbonyl 22, ether only 13, N-O 8,
O-O/S-O/S-S 4, thioether 3."""
import pandas as pd, numpy as np
t = pd.read_csv('long_analysis/candidate_table.csv')
ip = pd.read_csv('xtb_ip/ip_results_size40.csv')
reps = ['PEO', 'P5_T05_04', 'TT_06', '910001', '920003', 'LT_03', '920007', 'library_06', 'unconditional_06', 'unconditional_05']
quota = {'carbonyl': 22, 'ether only': 13, 'N-O': 8, 'O-O/S-O/S-S': 4, 'thioether': 3}
def is_rep(s):
    return any(str(s).endswith(r) or str(s) == r for r in reps)
t = t.drop_duplicates('PSMILES')  # identical oligomers need one calculation
t['rep'] = t.slot_id.astype(str).apply(lambda s: any(s == r or s.endswith('_' + r) or s.startswith(r + '_') for r in reps))
print('representatives found:', t.loc[t.rep, 'slot_id'].tolist())
rng = np.random.default_rng(20261118)
sel = []
for cls, q in quota.items():
    c = t[t.bond_class == cls]
    forced = c[c.rep]
    rest = c[~c.rep]
    k = max(0, q - len(forced))
    pick = rest.iloc[rng.permutation(len(rest))[:k]] if k else rest.iloc[:0]
    sel.append(pd.concat([forced, pick]))
S = pd.concat(sel)
S = S.merge(ip[['slot_id', 'IP_eV']].rename(columns={'IP_eV': 'IP_xtb'}), on='slot_id', how='left'); S['xtb_dir'] = S.slot_id
print(len(S), 'selected;', S.xtb_dir.isna().sum(), 'without xTB dir'); print(S.bond_class.value_counts().to_dict())
S[['study', 'group', 'slot_id', 'bond_class', 'rep', 'PSMILES', 'xtb_dir', 'IP_xtb', 'dIP_vs_PEO', 'oligomer_heavy_atoms']].to_csv('dft_ip/selection.csv', index=False)