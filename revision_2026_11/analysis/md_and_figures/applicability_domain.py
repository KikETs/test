"""R2-4: applicability-domain analysis of the PolyBERT-Ridge surrogate.

Inputs: surrogate training table + PolyBERT embeddings (from P4 prepared package),
candidate table (candidate_level_summary.csv), legacy old-vs-new table.
Similarity: Morgan radius-2, 2048-bit fingerprints of the endpoint-marked repeat unit; max Tanimoto to training set.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: f'{v:.4g}')

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = sys.argv[1]                        # folder holding inputs/surrogate_training.csv, inputs/surrogate_embeddings.npy
tr = pd.read_csv(os.path.join(PKG, 'inputs', 'surrogate_training.csv'))
X = np.load(os.path.join(PKG, 'inputs', 'surrogate_embeddings.npy'))
y = tr.log10_cond.values

# ---- 1. reproduce grouped OOF Ridge (StandardScaler fitted per training fold, alpha=1)
oof = np.full(len(y), np.nan)
for f in sorted(tr.fold.unique()):
    te = tr.fold.values == f
    sc = StandardScaler().fit(X[~te]); m = Ridge(alpha=1.0).fit(sc.transform(X[~te]), y[~te])
    oof[te] = m.predict(sc.transform(X[te]))
res = y - oof
r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
print(f'OOF reproduction: R2={r2:.3f} MAE={np.mean(np.abs(res)):.3f} Spearman={stats.spearmanr(y, oof)[0]:.3f}  (manuscript R2 0.457, MAE 0.137)')
sc_all = StandardScaler().fit(X); ridge_all = Ridge(alpha=1.0).fit(sc_all.transform(X), y)

# ---- 2. fingerprints
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def fp(s):
    m = Chem.MolFromSmiles(s)
    return gen.GetFingerprint(m) if m is not None else None
tr['fp'] = [fp(s) for s in tr.canonical_psmiles]
ok = tr.fp.notna().values
print('training fingerprints parsed:', ok.sum(), '/', len(tr))
fps = list(tr.fp[ok]); folds = tr.fold.values[ok]
# NN similarity of each training structure to OTHER folds (mirrors the grouped OOF setting)
nn_tr = np.zeros(ok.sum())
for i, f in enumerate(fps):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(f, fps))
    nn_tr[i] = sims[folds != folds[i]].max()
T = pd.DataFrame({'nn': nn_tr, 'abs_res': np.abs(res[ok]), 'res': res[ok], 'y': y[ok]})
bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
T['bin'] = pd.cut(T.nn, bins, right=False)
cal = T.groupby('bin', observed=True).agg(n=('nn', 'size'), med_abs=('abs_res', 'median'), q90_abs=('abs_res', lambda s: s.quantile(0.9)))
print('\n=== Training-set calibration: OOF |error| vs similarity to other folds'); print(cal)
print('Spearman(nn, |OOF error|) = %.3f' % stats.spearmanr(T.nn, T.abs_res)[0])
print('training NN similarity: median %.3f, 5th pct %.3f, 10th pct %.3f' % (np.median(nn_tr), np.quantile(nn_tr, 0.05), np.quantile(nn_tr, 0.10)))
q90_global = np.quantile(T.abs_res, 0.9)
# high-conductivity tail error
tail = T.y >= -3.5
print('OOF in label tail (log sigma >= -3.5): n=%d, median |err| %.3f, mean signed err (y - pred) %.3f' % (tail.sum(), T.abs_res[tail].median(), T.res[tail].mean()))

# ---- 3. candidates
C = pd.read_csv(os.path.join(HERE, 'candidate_level_summary.csv'))
C = C[C.study.isin(['uniform', 'P4', 'P5'])].copy()
# legacy structures from manuscript Table S11a are not in the CSV; take them from the legacy repo manifest if present, else S1 parsing
leg = pd.read_csv(os.path.join(HERE, 'legacy_psmiles_60.csv'))
C['id'] = pd.to_numeric(C.slot_id.str.replace('Traj_', ''), errors='coerce')
C = C.merge(leg[['id', 'psmiles']], on='id', how='left')
C['PSMILES'] = C.PSMILES.fillna(C.psmiles)
C['fp'] = [fp(s) for s in C.PSMILES]
print('candidate fingerprints parsed:', C.fp.notna().sum(), '/', len(C))
allfps = list(tr.fp[ok])
C['nn_train'] = [max(DataStructs.BulkTanimotoSimilarity(f, allfps)) for f in C.fp]
thr = np.quantile(nn_tr, 0.05)
C['outside'] = C.nn_train < thr
def arm(r):
    if r.study == 'uniform': return 'legacy ' + r.group
    if r.study == 'P4': return 'P4 ' + r.group
    return 'P5 ' + r.group
C['set'] = C.apply(arm, axis=1)
print('\n=== Candidate similarity to training set (max Tanimoto); domain threshold = training 5th pct %.3f' % thr)
print(C.groupby('set').agg(n=('nn_train', 'size'), median_nn=('nn_train', 'median'), min_nn=('nn_train', 'min'), n_outside=('outside', 'sum')))

# ---- 4. surrogate predictions for all candidates are not stored for P4/P5: reproduce with the same PolyBERT-Ridge? needs PolyBERT -> not available.
# relation between similarity and surrogate-MD discrepancy for legacy 60 (prediction archived)
Lg = C[C.study == 'uniform'].copy()
Lg['dlog'] = np.log10(Lg.pred) - Lg.l_cNE0
print('\n=== Legacy 60: similarity vs surrogate-MD discrepancy (new 100 ns, 3 independent packings)')
print('Spearman(nn, |dlog|) = %.3f (p=%.3g); Spearman(nn, signed dlog) = %.3f (p=%.3g)' % (
    *stats.spearmanr(Lg.nn_train, Lg.dlog.abs()), *stats.spearmanr(Lg.nn_train, Lg.dlog)))
Lg['sim_bin'] = pd.cut(Lg.nn_train, [0, 0.4, 0.5, 0.6, 1.01], right=False)
print(Lg.groupby('sim_bin', observed=True).agg(n=('dlog', 'size'), med_abs=('dlog', lambda s: s.abs().median()), med_signed=('dlog', 'median')))
# coverage of pred +- q90 band (OOF-calibrated) after removing the overall protocol offset
off = Lg.dlog.median()
inside = (Lg.dlog - off).abs() <= q90_global
print('protocol offset (median pred-MD) = %.3f log; share within OOF 90%% band after offset removal: %.2f (expected ~0.90)' % (off, inside.mean()))
print(Lg.assign(inside=inside).groupby('group').inside.mean())
# the short carbonyl / high-mobility class
print('\nhigh-mobility/low-dissociation candidates (freeLi<0.7 & cNE0>5e-4):')
hm = C[(C.freeLi < 0.7) & (C.cNE0 > 5e-4)]
print(hm[['set', 'PSMILES', 'nn_train', 'cNE0', 'freeLi']].to_string())
print('their median nn %.3f vs other candidates %.3f' % (hm.nn_train.median(), C.drop(hm.index).nn_train.median()))
print('\nall candidates sorted by similarity (lowest 15):')
print(C.sort_values('nn_train').head(15)[['set', 'PSMILES', 'nn_train', 'cNE0', 'freeLi']].to_string())
C.drop(columns=['fp']).to_csv(os.path.join(HERE, 'applicability_domain_candidates.csv'), index=False, encoding='utf-8-sig')
cal.to_csv(os.path.join(HERE, 'applicability_domain_calibration.csv'), encoding='utf-8-sig')
json.dump({'oof_R2': r2, 'threshold_nn_p05': float(thr), 'q90_abs_oof': float(q90_global), 'protocol_offset': float(off)}, open(os.path.join(HERE, 'applicability_domain_summary.json'), 'w'), indent=1)
