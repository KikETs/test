"""Which systems are worth extending beyond 100 ns? Per-candidate subdiffusion and drift diagnostics."""
import os, sys, numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: f'{v:.3g}')
HERE = os.path.dirname(os.path.abspath(__file__)); S = sys.argv[1]
tf = pd.read_pickle(os.path.join(S, 'tf.pkl'))
li = tf[tf.species == 'Li']
full = li[li.kind == 'full'].pivot_table(index=['study', 'slot_id', 'packing'], columns='method', values='loglog_beta')
full = full.rename(columns={'fixed_5_20ns': 'b5_20', 'fixed_10_25ns': 'b10_25', 'fixed_10_50ns': 'b10_50', 'full_0_100ns_compatibility_diagnostic': 'b0_100'})
D = li[(li.kind == 'full') & (li.method == 'fixed_10_50ns')].set_index(['study', 'slot_id', 'packing']).D_cm2s
blk = li[li.kind == 'block'].pivot_table(index=['study', 'slot_id', 'packing'], columns='segment_start_ns', values='D_cm2s')
drift = np.log10(blk[80.0] / blk[0.0])
r = full.join(D.rename('DLi')).join(drift.rename('drift'))
# displacement reached at 100 ns if MSD ~ 6 D t (nm^2): D[cm2/s] * 1e5 nm2/ns
r['msd100_nm2'] = 6 * r.DLi * 1e5 * 100
c = r.groupby(['study', 'slot_id']).median()
cand = pd.read_csv(os.path.join(HERE, 'polybert_ad_candidates.csv'))[['study', 'slot_id', 'set', 'PSMILES', 'cNE0', 'freeLi', 'flags']]
peo = pd.DataFrame([{'study': 'PEO', 'slot_id': 'PEO_01', 'set': 'PEO', 'PSMILES': '[*]CCO[*]', 'cNE0': 1.33e-3, 'freeLi': 0.994, 'flags': ''}])
cand = pd.concat([cand, peo])
c = c.reset_index().merge(cand, on=['study', 'slot_id'], how='left')
c['beta_rise'] = c.b10_50 - c.b5_20
print('beta(10-50) vs MSD at 100 ns, all 105 candidates + PEO:')
c['msd_bin'] = pd.cut(c.msd100_nm2, [0, 0.3, 1, 3, 10, 100])
print(c.groupby('msd_bin', observed=True).agg(n=('b10_50', 'size'), beta=('b10_50', 'median'), beta_rise=('beta_rise', 'median'), drift=('drift', 'median'), cNE0=('cNE0', 'median')))
print('\nSpearman beta vs log cNE0: %.2f' % c[['b10_50']].assign(l=np.log10(c.cNE0)).corr('spearman').iloc[0, 1])
keys = ['PEO_01', 'Traj_920003', 'Traj_920007', 'Traj_910001', 'Traj_911233', 'LT_03', 'TT_06', 'TT_04', 'library_06', 'unconditional_04', 'unconditional_03', 'unconditional_01',
        'P5_T05_04', 'P5_T05_01', 'P5_T04_02', 'P5_T03_04', 'Traj_929539', 'Traj_912118', 'P5_T01_03', 'Traj_964992']
print('\nshortlist:')
print(c.set_index('slot_id').loc[keys, ['set', 'PSMILES', 'cNE0', 'freeLi', 'b5_20', 'b10_50', 'b0_100', 'msd100_nm2', 'drift', 'flags']].to_string())
c.to_csv(os.path.join(HERE, 'extension_diagnostics.csv'), index=False, encoding='utf-8-sig')
