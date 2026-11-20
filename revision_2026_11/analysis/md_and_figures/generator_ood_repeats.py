"""Item 11: applicability-domain analysis (generator_ood.py) repeated for all five archived generation repeats.
Same threshold, sampling size, PolyBERT revision and Ridge head as generator_ood.py; writes generator_ood_repeats.csv.
Usage: python generator_ood_repeats.py <p4pkg dir> <FCD_runs dir>"""
import os, sys, json, glob
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__)); PKG, FCD = sys.argv[1], sys.argv[2]
N = 5000
tr = pd.read_csv(os.path.join(PKG, 'inputs', 'surrogate_training.csv'))
X = np.load(os.path.join(PKG, 'inputs', 'surrogate_embeddings.npy')).astype(float); y = tr.log10_cond.values
def canon(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    if sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) != 2: return None
    return Chem.MolToSmiles(m)
train_keys = {canon(s) for s in tr.PSMILES}
thr = json.load(open(os.path.join(HERE, 'polybert_ad_summary.json')))['thr95_knn5']

from sentence_transformers import SentenceTransformer
import torch
model = SentenceTransformer('xushijie/polyBERT', revision='e7dce434fb3eff37905dc114008660e5479ca9a8', device='cuda' if torch.cuda.is_available() else 'cpu')
sc = StandardScaler().fit(X); nn = NearestNeighbors(n_neighbors=5).fit(sc.transform(X))
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
MG = os.path.join(FCD, 'minGPT_cond_repeat5_of_50_results', 'generated_per_generation')
rows = []
for rep in range(1, 6):
    rng = np.random.default_rng(20261113 + rep)
    sets = {}
    for cond, cz in [('high', 1), ('low', 0)]:
        t = pd.read_csv(os.path.join(FCD, 'TransCVAE', f'condz_{cond}', f'repeat_{rep:02d}', f'all_novel_smiles_condz_{cond}.csv'))
        sets[f'TransCVAE {cond}'] = t.smiles.astype(str).tolist()
        g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(MG, f'generated_cond{cz}_repeat{rep:02d}_gen*.csv')))])
        g = g[(g.validity == 'ok') & (g.has_two_ends.astype(str) == 'True')]
        sets[f'minGPT {cond}'] = g.mol_smiles.astype(str).str.replace('[Au]', '[*]', regex=False).str.replace('[Cu]', '[*]', regex=False).tolist()
    for k, v in sets.items():
        keys = {}
        for s in v:
            c = canon(s)
            if c is not None and c not in train_keys: keys.setdefault(c, s)
        pool = list(keys); smi = list(rng.choice(pool, size=min(N, len(pool)), replace=False))
        E = model.encode(smi, batch_size=128, normalize_embeddings=False, show_progress_bar=False).astype(float)
        d = nn.kneighbors(sc.transform(E))[0].mean(axis=1); p = ridge.predict(E); top = np.argsort(-p)[:100]
        rows.append(dict(repeat=rep, set=k, n=len(smi), median_d=np.median(d), frac_outside=np.mean(d > thr),
                         top100_frac_outside=np.mean(d[top] > thr)))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(HERE, 'generator_ood_repeats.csv'), index=False)
print(R.groupby('set').agg(median_d_mean=('median_d', 'mean'), median_d_sd=('median_d', 'std'),
                           out_min=('frac_outside', 'min'), out_max=('frac_outside', 'max'),
                           top100_min=('top100_frac_outside', 'min'), top100_max=('top100_frac_outside', 'max')).round(3).to_string())
