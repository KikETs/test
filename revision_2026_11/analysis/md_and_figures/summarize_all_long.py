"""All extension trajectories: 100 ns vs 300/500 ns cNE0, Li diffusion, Li-chain metrics."""
import json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from compare_long import fetch, OUT, SRV

Y = Path(r'Y:\김영규\동역학 결과')
NP4 = pd.read_csv(Y / 'non_P4_postprocessing_20261109/replica_results.csv')
P4 = pd.read_csv(Y / 'iScience_P4_priority_20261021/postprocessing_20261107/replica_results.csv')
JOBS = [l.split('\t')[0] for l in (Path(__file__).parent / 'extension_server/long_analysis_jobs.tsv').read_text().splitlines() if l.strip()]

def ref(slot, p):
    R = P4 if slot.startswith(('TT_', 'LT_', 'library_', 'unconditional_')) else NP4
    r = R[(R.slot_id.astype(str) == slot) & (R.packing == p) & (R.association == 'baseline_O2_RDFmin') & (R.anion_marker == 'TFSI_N') & (R.method == 'fixed_10_50ns')]
    assert len(r) == 1, (slot, p, len(r)); return r.iloc[0]

rows = []
for job in JOBS:
    slot, p = job.rsplit('_p', 1); p = int(p); d = fetch(job)
    cd = d / 'chain'; cd.mkdir(exist_ok=True)
    for f in ['msd.npz', 'summary.json']:
        subprocess.run(['scp', '-q', f'{SRV}/{job}/chain_analysis/{f}', str(cd / f)], check=False)
    C = pd.read_csv(d / 'conductivity.csv'); F = pd.read_csv(d / 'transport_fits.csv'); S = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    CS = json.loads((cd / 'summary.json').read_text(encoding='utf-8')); r = ref(slot, p)
    full = C[C.scope.str.startswith('full')].set_index('method'); fb = F[F.kind == 'full']
    beta = lambda sp, m: float(fb[(fb.species == sp) & (fb.method == m)].loglog_beta.iloc[0])
    blocks = C[C.scope.str.startswith('block') & (C.method == 'fixed_10_50ns')].sigma_cNE0_S_cm.values
    row = {'system': slot, 'packing': p, 'ns': S['trajectory_ns'], 'boundary_nm': S['boundary_max_coordinate_difference_nm'],
           's100': r.sigma_cNE0_signed_S_cm, 's10_50': full.loc['fixed_10_50ns', 'sigma_cNE0_S_cm'],
           's20_100': full.loc['fixed_20_100ns', 'sigma_cNE0_S_cm'], 's50_150': full.loc['fixed_50_150ns', 'sigma_cNE0_S_cm'],
           'block_min': blocks.min(), 'block_max': blocks.max(),
           'DLi100': r.D_Li_cm2s, 'DLi50_150': full.loc['fixed_50_150ns', 'D_Li_cm2s'], 'DTFSI50_150': full.loc['fixed_50_150ns', 'D_TFSI_N_cm2s'],
           'bLi10_50': beta('Li', 'fixed_10_50ns'), 'bLi50_150': beta('Li', 'fixed_50_150ns'), 'bTFSI50_150': beta('TFSI_N', 'fixed_50_150ns'),
           'freeLi': full.loc['fixed_10_50ns', 'free_Li_fraction']}
    if 'skipped' not in CS:
        m = np.load(cd / 'msd.npz'); t = m['lag_ns']; q = (t >= 50) & (t <= 150)
        sl = lambda k: np.polyfit(t[q], m[k][q], 1)[0]
        row.update(het=CS['heteroatoms_within_cutoff_per_Li_mean'], C100=CS['C_intermittent_at_ns']['100'],
                   single=CS['chains_per_Li_fraction']['1'], nochain=CS['chains_per_Li_fraction']['0'],
                   Dcom=sl('chain_COM') / 6e5, Li_over_seg=sl('Li') / sl('polymer_heteroatom'))
    rows.append(row)
T = pd.DataFrame(rows)
T['dlog'] = np.log10(T.s50_150 / T.s100); T['dlog20'] = np.log10(T.s20_100 / T.s100)
T['tLi'] = T.DLi50_150 / (T.DLi50_150 + T.DTFSI50_150)
T.to_csv(OUT / 'all_long_summary.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(T.drop(columns=['boundary_nm']).to_string(float_format=lambda x: f'{x:.3g}'))
print('max boundary diff nm', T.boundary_nm.max())
G = T.groupby('system', sort=False).agg(n=('packing', 'size'), ns=('ns', 'max'), s100=('s100', 'mean'), s50_150=('s50_150', 'mean'),
                                         dlog=('dlog', 'mean'), dlog_min=('dlog', 'min'), dlog_max=('dlog', 'max'), dlog20=('dlog20', 'mean'),
                                         bLi=('bLi50_150', 'mean'), bTFSI=('bTFSI50_150', 'mean'), freeLi=('freeLi', 'mean'), tLi=('tLi', 'mean'),
                                         C100=('C100', 'mean'), single=('single', 'mean'), Li_over_seg=('Li_over_seg', 'mean'), Dcom=('Dcom', 'mean'))
print(G.to_string(float_format=lambda x: f'{x:.3g}'))
from scipy.stats import spearmanr
print('rank rho 100ns vs 50-150 (system means):', spearmanr(G.s100, G.s50_150).correlation, ' 20-100:', spearmanr(T.groupby('system').s100.mean(), T.groupby('system').s20_100.mean()).correlation)
peo = G.loc['PEO_01']
print('vs PEO (100 ns / long):', {s: (round(G.loc[s, 's100'] / peo.s100, 3), round(G.loc[s, 's50_150'] / peo.s50_150, 3)) for s in G.index})
G.to_csv(OUT / 'all_long_system_summary.csv')
