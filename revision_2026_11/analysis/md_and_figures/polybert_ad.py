"""PolyBERT-space applicability domain + reproduced surrogate predictions for all 104 MD candidates.

Same model/revision/Ridge as the P4 selection script (generate_rank_p4.py::rank):
SentenceTransformer('xushijie/polyBERT', revision e7dce434...), StandardScaler + Ridge(alpha=1) fitted on all 6,270 rows.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: f'{v:.4g}')

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = sys.argv[1]
tr = pd.read_csv(os.path.join(PKG, 'inputs', 'surrogate_training.csv'))
X = np.load(os.path.join(PKG, 'inputs', 'surrogate_embeddings.npy')).astype(float); y = tr.log10_cond.values

from sentence_transformers import SentenceTransformer
import torch
model = SentenceTransformer('xushijie/polyBERT', revision='e7dce434fb3eff37905dc114008660e5479ca9a8', device='cuda' if torch.cuda.is_available() else 'cpu')
anchors = np.array([0, 1, 2, 17, 101, 999, 3000, 6269])
chk = model.encode(tr.iloc[anchors].PSMILES.tolist(), batch_size=8, normalize_embeddings=False)
err = float(np.max(np.abs(chk - X[anchors])))
print(f'anchor check vs stored training embeddings: max abs error {err:.2e}  ->', 'OK' if err < 1e-4 else 'MISMATCH')

# candidates
C = pd.read_csv(os.path.join(HERE, 'applicability_domain_candidates.csv'))
E = model.encode(C.PSMILES.tolist(), batch_size=32, normalize_embeddings=False).astype(float)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
C['pred_log'] = ridge.predict(E)
leg = C.study == 'uniform'
print('legacy 60: reproduced vs archived prediction  max |diff| %.3f log, Spearman %.4f' % (
    np.max(np.abs(C.pred_log[leg] - np.log10(C.pred[leg]))), stats.spearmanr(C.pred_log[leg], np.log10(C.pred[leg]))[0]))

# ---- embedding-space distance (standardized space used by the Ridge head)
sc = StandardScaler().fit(X); Xs = sc.transform(X); Es = sc.transform(E)
k = 5
def knn_mean(ref, q, k, exclude_self=False):
    nn = NearestNeighbors(n_neighbors=k + int(exclude_self)).fit(ref); d, _ = nn.kneighbors(q)
    return d[:, int(exclude_self):].mean(axis=1)
# training: distance to OTHER folds (mirrors grouped OOF)
d_tr = np.zeros(len(y)); oof = np.zeros(len(y))
for f in sorted(tr.fold.unique()):
    te = tr.fold.values == f
    d_tr[te] = knn_mean(Xs[~te], Xs[te], k)
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[~te], y[~te]); oof[te] = m.predict(X[te])
res = np.abs(y - oof)
thr95 = np.quantile(d_tr, 0.95)
C['d_emb'] = knn_mean(Xs, Es, k)
C['outside_emb'] = C.d_emb > thr95
print(f'\ntraining 5-NN distance to other folds: median {np.median(d_tr):.2f}, 95th pct {thr95:.2f}')
T = pd.DataFrame({'d': d_tr, 'abs': res}); T['bin'] = pd.qcut(T.d, 5)
print('training OOF |error| by distance quintile:'); print(T.groupby('bin', observed=True)['abs'].agg(['size', 'median', lambda s: s.quantile(0.9)]))
print('Spearman(d, |OOF error|) = %.3f' % stats.spearmanr(T.d, T['abs'])[0])
far = T.d > thr95
print('training rows beyond 95th pct: median |err| %.3f vs inside %.3f' % (T['abs'][far].median(), T['abs'][~far].median()))

# ---- bootstrap Ridge spread (model uncertainty)
rng = np.random.default_rng(20261113); B = 100
boot = np.zeros((B, len(C))); boot_tr = []
for b in range(B):
    idx = rng.integers(0, len(y), len(y))
    mb = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[idx], y[idx]); boot[b] = mb.predict(E)
C['pred_sd_boot'] = boot.std(axis=0)

def setname(r):
    if r.study == 'uniform': return 'legacy ' + r.group
    return f'{r.study} {r.group}'
C['set'] = C.apply(setname, axis=1)
print('\n=== Embedding-space domain by set')
print(C.groupby('set').agg(n=('d_emb', 'size'), median_d=('d_emb', 'median'), n_outside=('outside_emb', 'sum'),
                           median_pred=('pred_log', 'median'), median_md=('l_cNE0', 'median'), median_bootsd=('pred_sd_boot', 'median')))
print('total outside (embedding): %d / %d ; fingerprint outside was %d' % (C.outside_emb.sum(), len(C), C.outside.sum()))
print('agreement fingerprint vs embedding outside flag: %.2f; Spearman(nn_train, d_emb) %.3f' % ((C.outside == C.outside_emb).mean(), stats.spearmanr(C.nn_train, C.d_emb)[0]))

# ---- prediction vs MD, all 104
C['dlog'] = C.pred_log - C.l_cNE0
print('\n=== predicted vs MD (new 100 ns, 3 packings)')
for name, s in [('all 104', C), ('legacy 60', C[leg]), ('P4 24', C[C.study == 'P4']), ('P5 20', C[C.study == 'P5'])]:
    print(f'{name}: Spearman {stats.spearmanr(s.pred_log, s.l_cNE0)[0]:.3f}, median pred-MD {s.dlog.median():.3f}, mean |pred-MD| {s.dlog.abs().mean():.3f}')
print('Spearman(d_emb, |pred-MD|) all: %.3f (p=%.3g); legacy: %.3f; P4+P5: %.3f' % (
    *stats.spearmanr(C.d_emb, C.dlog.abs()), stats.spearmanr(C.d_emb[leg], C.dlog[leg].abs())[0], stats.spearmanr(C.d_emb[~leg], C.dlog[~leg].abs())[0]))
print('Spearman(boot SD, |pred-MD|) all: %.3f (p=%.3g)' % stats.spearmanr(C.pred_sd_boot, C.dlog.abs()))
off = C.dlog.median(); q90 = np.quantile(res, 0.9)
ins = (C.dlog - off).abs() <= q90
print(f'coverage of OOF 90% band (+-{q90:.3f}) after removing offset {off:.3f}: {ins.mean():.2f}; inside-domain {ins[~C.outside_emb].mean():.2f} (n={(~C.outside_emb).sum()}), outside {ins[C.outside_emb].mean():.2f} (n={C.outside_emb.sum()})')
# P4: what did the surrogate expect per arm, and did MD follow?
P4 = C[C.study == 'P4']
print('\nP4 per arm: predicted vs MD'); print(P4.groupby('group').agg(pred_med=('pred_log', 'median'), md_med=('l_cNE0', 'median'), n_pred_ge_m4=('pred_log', lambda s: int((s >= -4).sum())), n_md_ge_m4=('l_cNE0', lambda s: int((s >= -4).sum())), n_outside=('outside_emb', 'sum')))
print(P4.sort_values(['group', 'pred_log'], ascending=[True, False])[['slot_id', 'PSMILES', 'pred_log', 'l_cNE0', 'd_emb', 'outside_emb', 'pred_sd_boot']].to_string())
# P5: surrogate response vs MD response to target
P5 = C[C.study == 'P5'].copy(); P5['l_t'] = np.log10(P5.target)
print('\nP5: Spearman target vs predicted %.3f, target vs MD %.3f, predicted vs MD %.3f' % (
    stats.spearmanr(P5.l_t, P5.pred_log)[0], stats.spearmanr(P5.l_t, P5.l_cNE0)[0], stats.spearmanr(P5.pred_log, P5.l_cNE0)[0]))
print(P5.groupby('group').agg(target=('target', 'first'), pred_med=('pred_log', 'median'), md_med=('l_cNE0', 'median')))
# high-mobility class in embedding space
hm = (C.freeLi < 0.7) & (C.cNE0 > 5e-4)
print('\nhigh-mobility class: median d_emb %.2f vs others %.2f; outside %d/%d; median pred-MD %.3f vs others %.3f' % (
    C.d_emb[hm].median(), C.d_emb[~hm].median(), C.outside_emb[hm].sum(), hm.sum(), C.dlog[hm].median(), C.dlog[~hm].median()))
print(C[hm][['set', 'PSMILES', 'd_emb', 'outside_emb', 'pred_log', 'l_cNE0']].to_string())
C.to_csv(os.path.join(HERE, 'polybert_ad_candidates.csv'), index=False, encoding='utf-8-sig')
json.dump({'anchor_max_abs_error': err, 'thr95_knn5': float(thr95), 'q90_oof': float(q90), 'offset_all': float(off)},
          open(os.path.join(HERE, 'polybert_ad_summary.json'), 'w'), indent=1)
