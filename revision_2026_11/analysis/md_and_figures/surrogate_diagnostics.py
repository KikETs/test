"""R1-1 / R1-2: why PolyBERT-Ridge reaches only R2 ~0.46. Uses the frozen grouped 4-fold split
(fold column) and the stored PolyBERT embeddings; writes long_analysis/surrogate_diagnostics.json.
(1) label-noise ceiling from repeated structures, (2) learning curve, (3) simpler baselines,
(4) where the errors sit (shrinkage toward the mean, chemistry)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

P4 = Path(r'C:\Users\yyy25\AppData\Local\Temp\claude\aa2a981dc4438ea4\a9f8a1b8-e140-417b-9260-17ce09708c09\scratchpad\p4pkg\inputs')
OUT = Path(__file__).resolve().parent / 'long_analysis'
T = pd.read_csv(P4 / 'surrogate_training.csv'); E = np.load(P4 / 'surrogate_embeddings.npy').astype(float)
y = T.log10_cond.to_numpy(float); folds = T.fold.to_numpy(); res = {'n': len(T), 'label_sd': float(y.std())}

def oof(make, X, frac=1.0, seed=0):
    pred = np.full(len(y), np.nan); rng = np.random.default_rng(seed)
    for f in np.unique(folds):
        tr = np.where(folds != f)[0]; te = np.where(folds == f)[0]
        if frac < 1:  # subsample whole structure groups
            g = T.canonical_psmiles.to_numpy()[tr]; ug = np.unique(g)
            keep = set(rng.choice(ug, int(round(frac * len(ug))), replace=False)); tr = tr[[x in keep for x in g]]
        m = make(); m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    return pred

ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
p = oof(ridge, E)
res['polybert_ridge'] = {'R2': r2_score(y, p), 'MAE': mean_absolute_error(y, p), 'spearman': spearmanr(y, p).correlation}

# (1) label noise from structures that appear more than once (same canonical polymer, separate trajectories)
g = T.groupby('canonical_psmiles').log10_cond
rep = T[T.canonical_psmiles.map(g.transform('size') if False else T.groupby('canonical_psmiles').log10_cond.transform('size')) > 1]
dev = rep.log10_cond - rep.groupby('canonical_psmiles').log10_cond.transform('mean')
k = rep.groupby('canonical_psmiles').size()
noise_var = float((dev ** 2).sum() / (len(rep) - len(k)))     # pooled within-structure variance
res['repeats'] = {'structures': int(len(k)), 'rows': int(len(rep)), 'within_sd': noise_var ** 0.5,
                  'R2_ceiling_single_label': 1 - noise_var / float(y.var())}

# (2) learning curve
lc = {}
for frac in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
    r = [r2_score(y, oof(ridge, E, frac, s)) for s in range(3 if frac < 1 else 1)]
    lc[frac] = (float(np.mean(r)), float(np.std(r)))
res['learning_curve_R2'] = lc

# (3) baselines on the same folds
mols = [Chem.MolFromSmiles(s.replace('[*]', '*')) for s in T.canonical_psmiles]
fp = np.array([np.array(AllChem.GetHashedMorganFingerprint(m, 2, nBits=2048).ToList()) for m in mols], float)
def desc(m):
    heavy = [a for a in m.GetAtoms() if a.GetAtomicNum() > 1]; n = max(len(heavy), 1)
    cnt = lambda z: sum(a.GetAtomicNum() == z for a in heavy) / n
    ether = len(m.GetSubstructMatches(Chem.MolFromSmarts('[CX4][OX2][CX4]')))
    carbonyl = len(m.GetSubstructMatches(Chem.MolFromSmarts('[CX3]=[OX1]')))
    return [cnt(8), cnt(7), cnt(16), cnt(9), n, rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumRotatableBonds(m) / n,
            ether / n, carbonyl / n, Descriptors.TPSA(m) / n, rdMolDescriptors.CalcFractionCSP3(m)]
D = np.array([desc(m) for m in mols], float)
rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0)
for name, make, X in [('morgan_ridge', lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)), fp),
                      ('morgan_rf', rf, fp), ('descriptor_rf', rf, D), ('descriptor_ridge', ridge, D),
                      ('polybert_rf', rf, E)]:
    q = oof(make, X); res[name] = {'R2': r2_score(y, q), 'MAE': mean_absolute_error(y, q), 'spearman': spearmanr(y, q).correlation}
    print(name, res[name])

# (4) where the errors sit
res['shrinkage_slope_pred_on_label'] = float(np.polyfit(y, p, 1)[0])
hi = y >= np.quantile(y, 0.95); lo = y <= np.quantile(y, 0.05)
res['mean_error_top5pct_label'] = float((p - y)[hi].mean()); res['mean_error_bottom5pct_label'] = float((p - y)[lo].mean())
res['abs_err_by_carbonyl_density'] = {}
cd = D[:, 8]
for lab, msk in [('no_carbonyl', cd == 0), ('carbonyl_low', (cd > 0) & (cd <= np.median(cd[cd > 0]))), ('carbonyl_high', cd > np.median(cd[cd > 0]))]:
    res['abs_err_by_carbonyl_density'][lab] = {'n': int(msk.sum()), 'MAE': float(np.abs(p - y)[msk].mean()), 'bias': float((p - y)[msk].mean())}

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    return float(o) if isinstance(o, (np.floating, float)) else o
OUT.mkdir(exist_ok=True); (OUT / 'surrogate_diagnostics.json').write_text(json.dumps(clean(res), indent=1))
print(json.dumps(clean(res), indent=1))
