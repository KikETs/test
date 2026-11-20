"""Item 10: the 6,270 HTP-MD labels mix 5 ns and 50 ns trajectories (simulation_length from the public
HTP-MD API, https://www.htpmd.matr.io/api/trajectories/aggregate?htpmd-version=1.0.1, read 2026-11-18).
Quantify the 50 ns vs 5 ns offset for the same polymer and the 5 ns-only label noise."""
import json
from pathlib import Path
import numpy as np, pandas as pd

IDS50 = [*range(27587, 27717), 27723, 27724, 27725]
P4 = Path(r'C:\Users\yyy25\AppData\Local\Temp\claude\aa2a981dc4438ea4\a9f8a1b8-e140-417b-9260-17ce09708c09\scratchpad\p4pkg\inputs')
T = pd.read_csv(P4 / 'surrogate_training.csv'); T['ns'] = np.where(T['Trajectory ID'].isin(IDS50), 50, 5)
print('labels by length', T.ns.value_counts().to_dict())
g = T.groupby('canonical_psmiles')
mixed = [k for k, d in g if (d.ns == 50).any() and (d.ns == 5).any()]
off = [d[d.ns == 50].log10_cond.mean() - d[d.ns == 5].log10_cond.mean() for k, d in g if k in set(mixed)]
off = np.array(off)
print('structures with both 5 and 50 ns', len(mixed), 'offset 50-5 ns median', round(np.median(off), 3), 'IQR', np.round(np.quantile(off, [.25, .75]), 3), 'fraction lower at 50 ns', round((off < 0).mean(), 3))
five = T[T.ns == 5]; s5 = five.groupby('canonical_psmiles').log10_cond
rep = five[s5.transform('size') > 1]
dev = rep.log10_cond - rep.groupby('canonical_psmiles').log10_cond.transform('mean'); k = rep.canonical_psmiles.nunique()
sd5 = float(np.sqrt((dev ** 2).sum() / (len(rep) - k)))
lab_sd = float(T.log10_cond.std())
res = {'n_5ns': int((T.ns == 5).sum()), 'n_50ns': int((T.ns == 50).sum()), 'structures_with_both': len(mixed),
       'offset_50_minus_5_median': float(np.median(off)), 'offset_iqr': np.quantile(off, [.25, .75]).tolist(),
       'frac_lower_at_50ns': float((off < 0).mean()), 'repeat5_structures': int(k), 'repeat5_rows': int(len(rep)),
       'within_sd_5ns': sd5, 'label_sd': lab_sd, 'R2_ceiling_5ns_noise': 1 - sd5 ** 2 / lab_sd ** 2}
print(json.dumps(res, indent=1))
p = Path('long_analysis/surrogate_diagnostics.json'); d = json.loads(p.read_text()); d['label_lengths'] = res; p.write_text(json.dumps(d, indent=1))
pd.Series(IDS50).to_csv('long_analysis/htpmd_50ns_trajectory_ids.csv', index=False, header=['trajectory_id'])
