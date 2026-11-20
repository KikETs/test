"""Bond-class medians of dIP vs PEO: GFN2-xTB over all candidates and wB97X/def2-SVP over the 47 converged
DFT oligomers; also the xTB medians restricted to the same 47 for a like-for-like comparison."""
import pandas as pd
from scipy.stats import spearmanr, pearsonr
t = pd.read_csv('long_analysis/candidate_table.csv')
x = pd.read_csv('xtb_ip/ip_results_size40.csv')
d = pd.read_csv('dft_ip/ip50_results.csv')
print('xtb columns:', list(x.columns)[:12])
tx = t.merge(x[['slot_id', 'IP_eV']], on='slot_id', how='inner')
print('xTB set: n =', len(tx), '| by class:', tx.bond_class.value_counts().to_dict())
if 'dIP_vs_PEO' in tx:
    print('xTB class medians (all):', tx.groupby('bond_class').dIP_vs_PEO.median().round(2).to_dict())
ok = d[d.status == 'ok'].copy()
peo = ok.loc[ok.slot_id == 'PEO_01']
ok['dIP_dft'] = ok.IP_dft_eV - float(peo.IP_dft_eV.iloc[0])
ok['dIP_xtb'] = ok.IP_xtb_eV - float(peo.IP_xtb_eV.iloc[0])
g = ok.groupby('bond_class')
print(pd.DataFrame({'n': g.size(), 'dft_median': g.dIP_dft.median().round(2), 'xtb_median_same': g.dIP_xtb.median().round(2)}))
print('dIP spearman all 47: %.3f, pearson %.3f' % (spearmanr(ok.dIP_dft, ok.dIP_xtb)[0], pearsonr(ok.dIP_dft, ok.dIP_xtb)[0]))
# carbonyl vs non-carbonyl
c = ok.bond_class == 'carbonyl'
print('carbonyl median dft %.2f vs others %.2f' % (ok[c].dIP_dft.median(), ok[~c].dIP_dft.median()))
print('fraction carbonyl above PEO (dft): %d/%d' % ((ok[c].dIP_dft > 0).sum(), c.sum()))
print('unconverged:', d[d.status != 'ok'][['slot_id', 'bond_class', 'IP_dft_eV', 'IP_xtb_eV']].to_string(index=False))
