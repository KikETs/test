"""Is leaving the surrogate's training domain specific to our TransCVAE, or shared by the minGPT reference?

For each generator x condition (repeat 1 of the archived 51,200-sample evaluation):
valid, two-ended, unique, novel-vs-training structures -> random sample (<= N) -> PolyBERT embedding (same model/revision)
-> mean distance to 5 nearest training structures in the standardized embedding space used by the Ridge head.
Also reports the surrogate-top-100 subset of each sample, since MD candidates are drawn from the top of the ranking.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda v: f'{v:.3g}')

HERE = os.path.dirname(os.path.abspath(__file__)); PKG, GEN = sys.argv[1], sys.argv[2]
N = 5000; rng = np.random.default_rng(20261113)
tr = pd.read_csv(os.path.join(PKG, 'inputs', 'surrogate_training.csv'))
X = np.load(os.path.join(PKG, 'inputs', 'surrogate_embeddings.npy')).astype(float); y = tr.log10_cond.values
def canon(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    if sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) != 2: return None
    return Chem.MolToSmiles(m)
train_keys = {canon(s) for s in tr.PSMILES}
thr = json.load(open(os.path.join(HERE, 'polybert_ad_summary.json')))['thr95_knn5']

sets = {}
for cond in ['high', 'low']:
    t = pd.read_csv(os.path.join(GEN, f'transcvae_{cond}.csv'))
    sets[f'TransCVAE (SELFIES-PSMILES) {cond}'] = t.smiles.astype(str).tolist()
    g = pd.read_csv(os.path.join(GEN, f'mingpt_{cond}.csv'))
    g = g[(g.validity == 'ok') & (g.has_two_ends.astype(str) == 'True')]
    sets[f'minGPT {cond}'] = g.mol_smiles.astype(str).str.replace('[Au]', '[*]', regex=False).str.replace('[Cu]', '[*]', regex=False).tolist()

clean = {}
for k, v in sets.items():
    keys = {}
    for s in v:
        c = canon(s)
        if c is not None and c not in train_keys: keys.setdefault(c, s)
    pool = list(keys)
    pick = list(rng.choice(pool, size=min(N, len(pool)), replace=False))
    clean[k] = pick
    print(f'{k}: raw {len(v)}, valid-unique-novel {len(pool)}, sampled {len(pick)}')

from sentence_transformers import SentenceTransformer
import torch
model = SentenceTransformer('xushijie/polyBERT', revision='e7dce434fb3eff37905dc114008660e5479ca9a8', device='cuda' if torch.cuda.is_available() else 'cpu')
sc = StandardScaler().fit(X); Xs = sc.transform(X)
nn = NearestNeighbors(n_neighbors=5).fit(Xs)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
rows = []; per = []
for k, smi in clean.items():
    E = model.encode(smi, batch_size=128, normalize_embeddings=False, show_progress_bar=False).astype(float)
    d = nn.kneighbors(sc.transform(E))[0].mean(axis=1); p = ridge.predict(E)
    top = np.argsort(-p)[:100]
    rows.append(dict(set=k, n=len(smi), median_d=np.median(d), frac_outside=np.mean(d > thr), hit_frac_pred=np.mean(p >= -4),
                     top100_median_d=np.median(d[top]), top100_frac_outside=np.mean(d[top] > thr), top100_median_pred=np.median(p[top])))
    per.append(pd.DataFrame({'set': k, 'smiles': smi, 'd_emb': d, 'pred_log': p}))
R = pd.DataFrame(rows)
print(f'\ntraining domain threshold (95th pct of training 5-NN distance to other folds) = {thr:.2f}')
print(R.to_string(index=False))
pd.concat(per).to_csv(os.path.join(HERE, 'generator_ood_samples.csv'), index=False, encoding='utf-8-sig')
R.to_csv(os.path.join(HERE, 'generator_ood_summary.csv'), index=False, encoding='utf-8-sig')
