"""Merge the three converged retries (ip3_retry.csv, retry3.py) into the 50-oligomer DFT table and recompute the
statistics quoted in answer G. Writes dft_ip/ip50_results_final.csv; ip50_results.csv is left unchanged."""
import pandas as pd
from scipy.stats import pearsonr, spearmanr

old = pd.read_csv('dft_ip/ip50_results.csv', dtype={'retry_cation': str, 'error': str})
new = pd.read_csv('dft_ip/ip3_retry.csv')
assert (new.status == 'ok').all() and len(new) == 3
cols = list(old.columns)
final = old.set_index('slot_id')
for _, r in new.iterrows():
    for c in ['E_neutral_Ha', 'E_cation_Ha', 'IP_dft_eV', 'conv_neutral', 'conv_cation', 't_neutral_s', 't_cation_s', 'status']:
        final.loc[r.slot_id, c] = r[c]
    final.loc[r.slot_id, 'retry_cation'] = 'retry3:' + r.stage
    final.loc[r.slot_id, 'error'] = ''
final = final.reset_index()[cols]
final.to_csv('dft_ip/ip50_results_final.csv', index=False)

ok = final[final.status == 'ok'].copy()
print(f'{len(final)} rows, {len(ok)} ok')
d, t = ok.IP_dft_eV.astype(float), ok.IP_xtb_eV.astype(float)
print('IP dft vs xtb: pearson %.3f spearman %.3f' % (pearsonr(d, t)[0], spearmanr(d, t)[0]))
off = d - t
print('offset mean %.2f sd %.2f range %.2f..%.2f' % (off.mean(), off.std(), off.min(), off.max()))
peo = ok[ok.slot_id == 'PEO_01'].iloc[0]
ok['dIP_dft'] = d - float(peo.IP_dft_eV)
ok['dIP_xtb'] = t - float(peo.IP_xtb_eV)
print('dIP spearman all: %.3f' % spearmanr(ok.dIP_dft, ok.dIP_xtb)[0])
reps = ok[ok.rep.astype(str) == 'True']
print('representatives n=%d dIP spearman %.3f' % (len(reps), spearmanr(reps.dIP_dft, reps.dIP_xtb)[0]))
diff = (ok.dIP_dft - ok.dIP_xtb).abs()
print('|dIP_dft - dIP_xtb| median %.2f max %.2f' % (diff.median(), diff.max()))
nopeo = ok[ok.slot_id != 'PEO_01']
g = nopeo.groupby('bond_class')
print(pd.DataFrame({'n': g.size(), 'dft_median': g.dIP_dft.median().round(2), 'xtb_median_same': g.dIP_xtb.median().round(2)}))
c = nopeo.bond_class == 'carbonyl'
print('carbonyl above PEO (dft): %d/%d' % ((nopeo[c].dIP_dft > 0).sum(), c.sum()))
print('the three retried:')
print(ok[ok.slot_id.isin(new.slot_id)][['slot_id', 'bond_class', 'IP_dft_eV', 'dIP_dft', 'dIP_xtb']].round(2).to_string(index=False))
