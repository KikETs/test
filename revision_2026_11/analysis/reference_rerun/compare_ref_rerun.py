"""Reference re-run (26 refs): separate production-setting effects from force-field effects.
Inputs:
  reference_rerun/cne0_results/Traj_<id>/<a|b>/conductivity_by_definition.csv  (run_ref_cne0.py on the 5090,
      frozen non-P4 estimators; protocol a = 1 fs V-rescale 100 ns, b = 2 fs Nose-Hoover 50 ns, both from the same nvt2)
  reference_rerun/reference_rerun_manifest_26.csv  (HTP-MD labels, LAMMPS/PCFF+)
  static_cne0_release .../reference_static_cNE0_reassessment_108.csv  (original GROMACS reassessment, old pipeline)
Selection matches the generated candidates: association baseline_O2_RDFmin, anion marker TFSI_N.
Writes reference_rerun/ref_rerun_values.csv and ref_rerun_summary.txt."""
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
OLD = Path(r'D:\고분자논문\f9\MY_PAPER_RELATED\gromacs_eval_pred_conductivity\reproducibility\static_cne0_release\data\reference\reference_static_cNE0_reassessment_108.csv')
M = pd.read_csv(HERE / 'reference_rerun_manifest_26.csv').rename(columns={'Trajectory ID': 'tid'})
old = pd.read_csv(OLD)
old = old.groupby('trajectory_id').agg(old_cNE0=('sigma_static_cNE0_S_cm', 'mean'), old_n=('replica', 'size')).reset_index()

rows = []
for tid in M.tid:
    for p in 'ab':
        f = HERE / 'cne0_results' / f'Traj_{tid}' / p / 'conductivity_by_definition.csv'
        if not f.exists():
            continue
        c = pd.read_csv(f)
        c = c[(c.association == 'baseline_O2_RDFmin') & (c.anion_marker == 'TFSI_N')]
        for _, r in c.iterrows():
            rows.append(dict(tid=tid, protocol=p, method=r.method, cNE0=r.sigma_cNE0_signed_S_cm, NE=r.sigma_NE_signed_S_cm,
                             DLi=r.D_Li_cm2s, DAn=r.D_anion_cm2s, freeLi=r.free_Li_fraction))
L = pd.DataFrame(rows)
def pick(p, method, col='cNE0'):
    s = L[(L.protocol == p) & (L.method == method)].set_index('tid')[col]
    return s
V = M[['tid', 'sample_group', 'CONDUCTIVITY', 'SMILES']].copy()
V['x'] = np.log10(V.CONDUCTIVITY)
V = V.merge(old, left_on='tid', right_on='trajectory_id', how='left').drop(columns='trajectory_id')
V['y_old'] = np.log10(V.old_cNE0)
for p in 'ab':
    for method, tag in [('fixed_10_50ns', ''), ('fixed_5_20ns', '_5_20')]:
        s = pick(p, method)
        V[f'y{p}{tag}'] = V.tid.map(lambda t: np.log10(s[t]) if t in s and s[t] > 0 else np.nan)
    for col in ['DLi', 'DAn', 'freeLi']:
        s = pick(p, 'fixed_10_50ns', col); V[f'{col}_{p}'] = V.tid.map(s)
sb_full = pick('b', 'full_0_50ns_compatibility_diagnostic')
V['yb_full'] = V.tid.map(lambda t: np.log10(sb_full[t]) if t in sb_full and sb_full[t] > 0 else np.nan)
sa_full = pick('a', 'full_0_100ns_compatibility_diagnostic')
V['ya_full'] = V.tid.map(lambda t: np.log10(sa_full[t]) if t in sa_full and sa_full[t] > 0 else np.nan)
V.to_csv(HERE / 'ref_rerun_values.csv', index=False)

out = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)
ok = V.dropna(subset=['ya', 'yb'])
say(f'refs with both protocols: {len(ok)} / {len(V)}; by group', ok.sample_group.value_counts().to_dict())
say('nonpositive/missing a:', V.ya.isna().sum(), ' b:', V.yb.isna().sum())

# 1. production-setting effect (same nvt2, same window 10-50 ns)
d = ok.ya - ok.yb
say('\n[1] setting effect ya - yb (10-50 ns): median %.3f, IQR %.3f..%.3f, mean %.3f, n>0 %d/%d, wilcoxon p %.3g'
    % (d.median(), d.quantile(.25), d.quantile(.75), d.mean(), (d > 0).sum(), len(d), wilcoxon(d).pvalue))
for g, gg in ok.groupby('sample_group'):
    say('   %-7s n=%d median %.3f' % (g, len(gg), (gg.ya - gg.yb).median()))
for col in ['DLi', 'DAn']:
    r = np.log10(ok[f'{col}_a'] / ok[f'{col}_b'])
    say('   log10 %s a/b median %.3f IQR %.3f..%.3f' % (col, r.median(), r.quantile(.25), r.quantile(.75)))
say('   free Li fraction a %.3f vs b %.3f (medians)' % (ok.freeLi_a.median(), ok.freeLi_b.median()))
say('   spearman ya vs yb %.3f' % spearmanr(ok.ya, ok.yb).correlation)

# 2. reproducibility of the old reassessment by protocol b (same settings, rebuilt systems, full 0-50 window)
r = V.dropna(subset=['yb_full', 'y_old'])
dd = r.yb_full - r.y_old
say('\n[2] yb_full (0-50) - y_old: n=%d median %.3f IQR %.3f..%.3f, spearman %.3f'
    % (len(r), dd.median(), dd.quantile(.25), dd.quantile(.75), spearmanr(r.yb_full, r.y_old).correlation))

# 3. agreement with HTP-MD labels under each protocol (same 26 refs)
def agreement(col, name):
    q = V.dropna(subset=[col])
    rho = spearmanr(q.x, q[col]).correlation
    off = (q[col] - q.x)
    med = q.groupby('sample_group').apply(lambda g: 10 ** (g[col] - g.x).median(), include_groups=False).round(2).to_dict()
    flips = []
    for i, j in combinations(q.index, 2):
        dx = q.x[i] - q.x[j]; dy = q[col][i] - q[col][j]
        if dx: flips.append((abs(dx), np.sign(dx) != np.sign(dy)))
    F = pd.DataFrame(flips, columns=['sep', 'flip'])
    F['bin'] = pd.cut(F.sep, [0, .25, .5, 1, 2, 10])
    fb = F.groupby('bin', observed=True).flip.agg(['mean', 'size']).round(3)
    k_top = (q.sample_group == 'top').sum(); k_bot = (q.sample_group == 'bottom').sum()
    top_rec = (q.nlargest(k_top, col).sample_group == 'top').sum()
    bot_rec = (q.nsmallest(k_bot, col).sample_group == 'bottom').sum()
    thr = ((q.x >= -4) == (q[col] >= -4)).sum()
    say(f'\n[3] {name} (n={len(q)}): spearman vs HTP-MD %.3f; median ratio by stratum {med}; overall median ratio %.2f'
        % (rho, 10 ** off.median()))
    say(f'    top recovered {top_rec}/{k_top}, bottom recovered {bot_rec}/{k_bot}, threshold 1e-4 agreement {thr}/{len(q)}')
    say('    pair flips by HTP-MD separation:', fb.reset_index().astype(str).values.tolist())
    mid = q[q.sample_group == 'middle']
    say('    middle spearman %.3f (n=%d)' % (spearmanr(mid.x, mid[col]).correlation, len(mid)))
agreement('ya', 'protocol a (1 fs V-rescale 100 ns, window 10-50)')
agreement('yb', 'protocol b (2 fs Nose-Hoover 50 ns, window 10-50)')
agreement('yb_full', 'protocol b, window 0-50 (as original reassessment)')
agreement('y_old', 'original reassessment (old pipeline), same 26')

say('\nper-reference values (log10 S/cm):')
say(V[['tid', 'sample_group', 'x', 'y_old', 'yb_full', 'yb', 'ya']].round(2).to_string(index=False))
(HERE / 'ref_rerun_summary.txt').write_text('\n'.join(out), encoding='utf-8')
