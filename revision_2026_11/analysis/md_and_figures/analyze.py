import pandas as pd, numpy as np, os
from scipy import stats
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
pd.set_option('display.float_format', lambda v: f'{v:.4g}')
OUT = os.path.dirname(os.path.abspath(__file__))
rep = pd.read_pickle(os.path.join(OUT, 'rep.pkl')); tf = pd.read_pickle(os.path.join(OUT, 'tf.pkl')); rdf = pd.read_pickle(os.path.join(OUT, 'rdf.pkl'))

# ---------- legacy group labels
grp = {}
for i in range(910000, 910010): grp[i] = 'TT-top'
for i in [910195, 910341, 910608, 910831, 911008, 911233, 911337, 911692, 911758, 912027]: grp[i] = 'TT-middle'
for i in range(912116, 912126): grp[i] = 'TT-bottom'
for i in range(920000, 920010): grp[i] = 'LT-top'
for i in [923637, 925927, 929539, 937091, 940962, 946267, 949935, 952800, 956920, 961779]: grp[i] = 'LT-middle'
for i in range(964989, 964999): grp[i] = 'LT-bottom'
pred = {910000: 1.85e-3, 910001: 1.825e-3, 910002: 1.749e-3, 910003: 1.739e-3, 910004: 1.737e-3, 910005: 1.712e-3, 910006: 1.700e-3, 910007: 1.697e-3, 910008: 1.677e-3, 910009: 1.674e-3,
        910195: 1.302e-3, 910341: 1.166e-3, 910608: 1.036e-3, 910831: 9.445e-4, 911008: 8.774e-4, 911233: 7.877e-4, 911337: 7.380e-4, 911692: 5.592e-4, 911758: 5.305e-4, 912027: 3.831e-4,
        912116: 2.538e-4, 912117: 2.514e-4, 912118: 2.449e-4, 912119: 2.335e-4, 912120: 2.330e-4, 912121: 2.187e-4, 912122: 2.158e-4, 912123: 2.101e-4, 912124: 1.774e-4, 912125: 1.662e-4,
        920000: 5.386e-4, 920001: 4.478e-4, 920002: 3.023e-4, 920003: 2.798e-4, 920004: 2.683e-4, 920005: 2.609e-4, 920006: 2.401e-4, 920007: 2.049e-4, 920008: 2.019e-4, 920009: 2.0e-4,
        923637: 5.015e-5, 925927: 4.445e-5, 929539: 3.905e-5, 937091: 3.241e-5, 940962: 2.993e-5, 946267: 2.723e-5, 949935: 2.551e-5, 952800: 2.424e-5, 956920: 2.223e-5, 961779: 1.924e-5,
        964989: 1.113e-5, 964990: 1.091e-5, 964991: 1.084e-5, 964992: 1.060e-5, 964993: 1.060e-5, 964994: 1.043e-5, 964995: 1.022e-5, 964996: 1.012e-5, 964997: 9.838e-6, 964998: 9.419e-6}

def tid(s):
    return int(s.replace('Traj_', '')) if s.startswith('Traj_') else None

rep['group'] = None
m = rep.study == 'uniform'
rep.loc[m, 'group'] = rep.loc[m, 'slot_id'].map(lambda s: grp.get(tid(s)))
rep.loc[rep.study == 'P4', 'group'] = rep.loc[rep.study == 'P4', 'arm']
rep.loc[rep.study == 'P5', 'group'] = rep.loc[rep.study == 'P5', 'slot_id'].str[3:6]
rep.loc[rep.study == 'PEO', 'group'] = 'PEO'
print('missing groups:', rep.group.isna().sum())

def sel(df, method='fixed_10_50ns', assoc='baseline_O2_RDFmin', anion='TFSI_N'):
    return df[(df.method == method) & (df.association == assoc) & (df.anion_marker == anion)].copy()

def coll(method='fixed_10_50ns', species='collective'):
    d = tf[(tf.species == species) & (tf.kind == 'full') & (tf.method == method)][['study', 'slot_id', 'packing', 'sigma_signed_S_cm', 'status', 'R2', 'loglog_beta']].copy()
    return d.rename(columns={'sigma_signed_S_cm': 'sig_coll'})

# ---------- primary replica table
P = sel(rep)[['study', 'group', 'slot_id', 'packing', 'sigma_cNE0_signed_S_cm', 'sigma_NE_signed_S_cm', 'D_Li_cm2s', 'D_anion_cm2s', 'positive_self_slopes', 'free_Li_fraction', 'free_TFSI_fraction', 'target_S_cm']]
P = P.merge(coll(), on=['study', 'slot_id', 'packing'], how='left')
Pf = sel(rep, method='full_0_100ns_compatibility_diagnostic')[['study', 'slot_id', 'packing', 'sigma_cNE0_signed_S_cm']].rename(columns={'sigma_cNE0_signed_S_cm': 'cNE0_full100'})
P = P.merge(Pf, on=['study', 'slot_id', 'packing'], how='left')
P = P.merge(rdf, on=['study', 'slot_id', 'packing'], how='left')
P.rename(columns={'sigma_cNE0_signed_S_cm': 'cNE0', 'sigma_NE_signed_S_cm': 'NE'}, inplace=True)
print('\n=== replica QA')
print('n replicas', len(P), ' nonpositive cNE0:', (P.cNE0 <= 0).sum(), ' nonpositive coll:', (P.sig_coll <= 0).sum(), ' self-slope False:', (~P.positive_self_slopes.astype(bool)).sum())
print(P[P.sig_coll <= 0][['study', 'group', 'slot_id', 'packing', 'cNE0', 'sig_coll']])

for c in ['cNE0', 'NE', 'sig_coll', 'cNE0_full100', 'D_Li_cm2s']:
    P['l_' + c] = np.log10(P[c].where(P[c] > 0))

# ---------- candidate-level
agg = P.groupby(['study', 'group', 'slot_id']).agg(
    n=('cNE0', 'size'), cNE0=('cNE0', 'mean'), cNE0_sd=('cNE0', 'std'), l_cNE0=('l_cNE0', 'mean'), l_cNE0_sd=('l_cNE0', 'std'),
    coll=('sig_coll', 'mean'), coll_sd=('sig_coll', 'std'), l_coll=('l_sig_coll', 'mean'), NE=('NE', 'mean'), cNE0_full100=('cNE0_full100', 'mean'),
    DLi=('D_Li_cm2s', 'mean'), freeLi=('free_Li_fraction', 'mean'), rdfmin=('rdf_O_min_nm', 'mean'), target=('target_S_cm', 'first')).reset_index()
agg['tLi_self'] = np.nan
agg.to_pickle(os.path.join(OUT, 'agg.pkl')); P.to_pickle(os.path.join(OUT, 'P.pkl'))

def gsum(df, col='l_cNE0'):
    return df.groupby('group')[col].agg(['size', 'median', 'mean', 'min', 'max'])

# ================= PEO
print('\n=== PEO reference (3 packings)')
print(P[P.study == 'PEO'][['packing', 'cNE0', 'NE', 'sig_coll', 'cNE0_full100', 'D_Li_cm2s', 'free_Li_fraction', 'rdf_O_min_nm']])
peo = agg[agg.study == 'PEO'].iloc[0]
print('PEO mean cNE0 %.3g, coll %.3g' % (peo.cNE0, peo.coll))

# ================= uniform legacy 60
U = agg[agg.study == 'uniform'].copy()
U['tid'] = U.slot_id.map(tid); U['pred'] = U.tid.map(pred); U['l_pred'] = np.log10(U.pred)
print('\n=== LEGACY 60: group summary log10 cNE0 (10-50 ns window, 3 independent packings x 100 ns)')
order = ['TT-top', 'TT-middle', 'TT-bottom', 'LT-top', 'LT-middle', 'LT-bottom']
print(gsum(U).reindex(order))
print('collective:'); print(gsum(U, 'l_coll').reindex(order))
print('full 0-100 compat:'); U['l_full'] = np.log10(U.cNE0_full100); print(gsum(U, 'l_full').reindex(order))
def mw(a, b, col='l_cNE0'):
    x = U[U.group == a][col].dropna(); y = U[U.group == b][col].dropna()
    r = stats.mannwhitneyu(x, y, alternative='two-sided', method='exact')
    d = (np.sign(np.subtract.outer(x.values, y.values))).mean()
    return f'{a} vs {b}: dmedian={x.median() - y.median():.3f}  delta={d:.2f}  p={r.pvalue:.3g}'
for a, b in [('TT-top', 'LT-top'), ('TT-top', 'TT-middle'), ('TT-top', 'TT-bottom'), ('LT-top', 'LT-middle'), ('LT-middle', 'LT-bottom'), ('TT-middle', 'LT-top'), ('TT-bottom', 'LT-top')]:
    print('  cNE0', mw(a, b), ' | coll', mw(a, b, 'l_coll'))
print('Spearman pred vs MD (60):', stats.spearmanr(U.l_pred, U.l_cNE0), ' coll:', stats.spearmanr(U.l_pred, U.l_coll))
for g in ['TT', 'LT']:
    s = U[U.group.str.startswith(g)]; print(f'  within {g} pool Spearman:', stats.spearmanr(s.l_pred, s.l_cNE0))
U['dlog'] = U.l_pred - U.l_cNE0
print('surrogate-MD by group (mean |dlog|, median ratio pred/MD):')
print(U.groupby('group').apply(lambda s: pd.Series({'mean_abs': s.dlog.abs().mean(), 'median_ratio': 10 ** s.dlog.median()})).reindex(order))
print('overall mean |dlog| %.3f median ratio %.3f' % (U.dlog.abs().mean(), 10 ** U.dlog.median()))
print('\nTop 10 legacy by cNE0:')
print(U.sort_values('cNE0', ascending=False).head(10)[['slot_id', 'group', 'pred', 'cNE0', 'cNE0_sd', 'coll', 'freeLi', 'DLi']])
print('920003 detail:'); print(P[P.slot_id == 'Traj_920003'][['packing', 'cNE0', 'sig_coll', 'cNE0_full100', 'free_Li_fraction', 'D_Li_cm2s']])
print('n legacy candidates >= PEO cNE0:', (U.cNE0 >= peo.cNE0).sum(), ' >=1e-4:', (U.cNE0 >= 1e-4).sum())

# ---- packing variance: ICC on log10
print('\n=== Packing-to-packing variability (log10 cNE0)')
for st in ['uniform', 'P4', 'P5']:
    d = P[P.study == st].dropna(subset=['l_cNE0'])
    w = d.groupby('slot_id').l_cNE0.var(ddof=1).mean()
    b = d.groupby('slot_id').l_cNE0.mean().var(ddof=1)
    k = d.groupby('slot_id').size().mean()
    icc = (b - w / k) / (b - w / k + w)
    print(f'{st}: within-candidate SD={np.sqrt(w):.3f} log units, between-candidate SD of means={np.sqrt(b):.3f}, ICC(1)~{icc:.3f}, median within-cand range={d.groupby("slot_id").l_cNE0.agg(lambda s: s.max() - s.min()).median():.3f}')
# Legacy: packing_01 (original configuration) vs new packings
d = P[P.study == 'uniform'].pivot_table(index='slot_id', columns='packing', values='l_cNE0')
print('Spearman between packings (legacy 60):', {f'{a}-{b}': round(stats.spearmanr(d[a], d[b], nan_policy='omit')[0], 3) for a, b in [(1, 2), (1, 3), (2, 3)]})
print('mean log10 shift p1 - mean(p2,p3): %.3f' % (d[1] - d[[2, 3]].mean(axis=1)).mean())
# rank stability of top-10 under packing resampling
U2 = U.set_index('slot_id')
top10 = set(U2.l_cNE0.nlargest(10).index)
for pk in [1, 2, 3]:
    s = set(d[pk].nlargest(10).index); print(f'  top10 overlap packing{pk}-only vs 3-pack mean: {len(s & top10)}')
print('  top10 overlap packing1-only vs mean(p2,p3):', len(set(d[1].nlargest(10).index) & set(d[[2, 3]].mean(axis=1).nlargest(10).index)))

# ================= P4 matched budget
print('\n=== P4 matched-budget arms (6 candidates x 3 independent packings x 100 ns)')
A = agg[agg.study == 'P4'].copy()
print(A.sort_values(['group', 'slot_id'])[['group', 'slot_id', 'n', 'cNE0', 'cNE0_sd', 'coll', 'coll_sd', 'NE', 'freeLi', 'DLi', 'rdfmin']])
for thr in [1e-4, 3e-4, peo.cNE0]:
    print(f' yield cNE0>={thr:.3g}:', A.groupby('group').apply(lambda s: int((s.cNE0 >= thr).sum())).to_dict(), ' | coll:', A.groupby('group').apply(lambda s: int((s.coll >= thr).sum())).to_dict())
print(gsum(A)); print(gsum(A, 'l_coll'))
print('Kruskal across 4 arms (cand-level log cNE0):', stats.kruskal(*[A[A.group == g].l_cNE0 for g in A.group.unique()]))
for a, b in [('TT', 'unconditional'), ('TT', 'library'), ('TT', 'LT'), ('LT', 'unconditional'), ('unconditional', 'library')]:
    x = A[A.group == a].l_cNE0; y = A[A.group == b].l_cNE0
    r = stats.mannwhitneyu(x, y, method='exact'); dd = np.sign(np.subtract.outer(x.values, y.values)).mean()
    print(f'  {a} vs {b}: dmed={x.median() - y.median():.3f} delta={dd:.2f} p={r.pvalue:.3g}')
# replica-level threshold success probability with packing uncertainty: candidate success if all 3 packings >= 1e-4
print(' candidates with all 3 packings >=1e-4:', P[P.study == 'P4'].groupby(['group', 'slot_id']).cNE0.min().ge(1e-4).groupby('group').sum().to_dict())

# ================= P5 target response
print('\n=== P5 target response (5 targets x 4 candidates x 3 packings)')
B = agg[agg.study == 'P5'].copy()
B['l_target'] = np.log10(B.target)
print(B.sort_values(['group', 'slot_id'])[['group', 'slot_id', 'target', 'n', 'cNE0', 'cNE0_sd', 'coll', 'freeLi', 'DLi']])
print(B.groupby('group').agg(target=('target', 'first'), med_l_cNE0=('l_cNE0', 'median'), mean_l_cNE0=('l_cNE0', 'mean'), med_l_coll=('l_coll', 'median'), n_ge_1e4=('cNE0', lambda s: int((s >= 1e-4).sum()))))
print('Spearman target vs cand MD cNE0:', stats.spearmanr(B.l_target, B.l_cNE0), ' coll:', stats.spearmanr(B.l_target, B.l_coll))
print('Kendall tau target vs MD:', stats.kendalltau(B.l_target, B.l_cNE0))
# Jonckheere-Terpstra via kendall on groups is ok approx; also linear slope
sl = stats.linregress(B.l_target, B.l_cNE0); print(f'OLS slope dlogMD/dlogTarget={sl.slope:.3f} (se {sl.stderr:.3f}) p={sl.pvalue:.3g}')
# P5 structures
import json
m5 = json.load(open(r"Y:\김영규\동역학 결과\non_P4_postprocessing_20261109\source_metadata\P5_manifest_snapshot.json", encoding='utf-8'))
s5 = {j['slot_id']: j['PSMILES'] for j in m5['jobs']}
B['PSMILES'] = B.slot_id.map(s5)
print(B.sort_values(['group', 'slot_id'])[['group', 'slot_id', 'PSMILES', 'cNE0']].to_string())

# ================= Sensitivity: association / anion marker / window, cNE0 vs collective
print('\n=== Estimator sensitivity (candidate-level, all 105 candidates)')
base = sel(rep).groupby(['study', 'slot_id']).sigma_cNE0_signed_S_cm.mean()
res = []
for (me, asn, an), d in rep.groupby(['method', 'association', 'anion_marker']):
    v = d.groupby(['study', 'slot_id']).sigma_cNE0_signed_S_cm.mean().reindex(base.index)
    ok = (v > 0) & (base > 0)
    rho = stats.spearmanr(np.log10(base[ok]), np.log10(v[ok]))[0]
    t10 = len(set(base.nlargest(10).index) & set(v.nlargest(10).index))
    res.append((me, asn, an, ok.sum(), rho, t10, np.median(np.log10(v[ok]) - np.log10(base[ok]))))
print(pd.DataFrame(res, columns=['method', 'assoc', 'anion', 'n', 'spearman_vs_base', 'top10_overlap', 'median_log_shift']).sort_values('spearman_vs_base').to_string())
ag = agg.copy(); ok = ag.coll > 0
print('cNE0 vs collective (10-50 ns), candidate level n=%d: spearman %.3f, top10 overlap %d, median log(coll/cNE0) %.3f' % (
    ok.sum(), stats.spearmanr(ag.l_cNE0[ok], ag.l_coll[ok])[0], len(set(ag.nlargest(10, 'cNE0').slot_id) & set(ag.nlargest(10, 'coll').slot_id)), np.median(ag.l_coll[ok] - ag.l_cNE0[ok])))
ag['l_NE'] = np.log10(ag.NE); print('cNE0/NE median by study:', (ag.cNE0 / ag.NE).groupby(ag.study).median().to_dict())

# ================= time convergence: prefix and blocks (collective + Li, fixed_5_10 ns lag window)
print('\n=== Time dependence (Li D, 5-10 ns lag window, prefix 25/50/75/100 ns)')
pr = tf[(tf.kind == 'prefix') & (tf.species == 'Li')][['study', 'slot_id', 'packing', 'trajectory_ns', 'D_cm2s']]
pv = pr.pivot_table(index=['study', 'slot_id', 'packing'], columns='trajectory_ns', values='D_cm2s')
r = np.log10(pv[50.0] / pv[100.0]); r2 = np.log10(pv[75.0] / pv[100.0])
print('|log10 D(50)/D(100)| median %.3f, 90th pct %.3f; |log D75/D100| median %.3f' % (r.abs().median(), r.abs().quantile(0.9), r2.abs().median()))
bl = tf[(tf.kind == 'block') & (tf.species == 'Li')][['study', 'slot_id', 'packing', 'segment_start_ns', 'D_cm2s']]
bv = bl.groupby(['study', 'slot_id', 'packing']).D_cm2s.agg(lambda s: np.log10(s[s > 0]).std())
print('Li D block-to-block SD (log10) median %.3f' % bv.median())
bt = bl.pivot_table(index=['study', 'slot_id', 'packing'], columns='segment_start_ns', values='D_cm2s')
drift = np.log10(bt[80.0] / bt[0.0])
print('Li D drift last block vs first block, median log10 %.3f (positive=faster later), frac>0 %.2f' % (drift.median(), (drift > 0).mean()))
cb = tf[(tf.kind == 'block') & (tf.species == 'collective')]
print('collective block fits nonpositive: %d / %d' % ((cb.sigma_signed_S_cm <= 0).sum(), len(cb)))
# MSD beta in 10-50 window for Li
bb = tf[(tf.kind == 'full') & (tf.species == 'Li') & (tf.method == 'fixed_10_50ns')]
print('Li loglog beta in 10-50 ns: median %.3f; frac beta>=0.9: %.2f; frac>=0.8: %.2f' % (bb.loglog_beta.median(), (bb.loglog_beta >= 0.9).mean(), (bb.loglog_beta >= 0.8).mean()))
print(bb.groupby('study').loglog_beta.median())
# Does ranking change between 50 ns prefix and 100 ns?
cand_D = pv.groupby(level=[0, 1]).mean()
print('Spearman candidate Li D prefix50 vs 100:', stats.spearmanr(cand_D[50.0], cand_D[100.0])[0], ' prefix25 vs 100:', stats.spearmanr(cand_D[25.0], cand_D[100.0])[0])
U.to_pickle(os.path.join(OUT, 'U.pkl')); A.to_pickle(os.path.join(OUT, 'A.pkl')); B.to_pickle(os.path.join(OUT, 'B.pkl'))
