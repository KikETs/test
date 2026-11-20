"""Compare 500 ns extension analysis with the 100 ns three-packing values."""
import sys, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'long_analysis'
SRV = 'user@<private-host>:research/iscience_extension_300ns_20261113/jobs'
Y = Path(r'Y:\김영규\동역학 결과')
REF = {'PEO_01': (Y / 'non_P4_postprocessing_20261109/replica_results.csv', 'slot_id'),
       'TT_06': (Y / 'iScience_P4_priority_20261021/postprocessing_20261107/replica_results.csv', 'slot_id')}

def fetch(job):
    d = OUT / job; d.mkdir(parents=True, exist_ok=True)
    for f in ['transport_fits.csv', 'conductivity.csv', 'summary.json', 'MSD_curves.npz', 'rdf_extension.xvg', 'thermo_ext.xvg', 'block_populations.npz']:
        subprocess.run(['scp', '-q', f'{SRV}/{job}/analysis_long/{f}', str(d / f)], check=True)
    return d

def ref100(slot):
    p, col = REF[slot]; r = pd.read_csv(p)
    r = r[(r[col] == slot) & (r.association == 'baseline_O2_RDFmin') & (r.anion_marker == 'TFSI_N')]
    return r[['method', 'packing', 'sigma_cNE0_signed_S_cm', 'sigma_NE_signed_S_cm', 'D_Li_cm2s', 'D_anion_cm2s', 'free_Li_fraction']]

for job in (sys.argv[1:] if __name__ == '__main__' else []):
    d = fetch(job); slot = job.rsplit('_p', 1)[0]
    S = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    C = pd.read_csv(d / 'conductivity.csv'); F = pd.read_csv(d / 'transport_fits.csv')
    print(f'\n===== {job}  ({S["trajectory_ns"]} ns) =====')
    print('boundary dup:', S['boundary_duplicate_frame'], 'err nm:', S['boundary_max_coordinate_difference_nm'],
          '| cutoff 0-100:', S['cutoff_nm_from_0_100ns'], 'ext RDF min:', S['rdf_extension_first_min_nm'])
    th = np.loadtxt(d / 'thermo_ext.xvg'); print('ext T mean/sd %.2f / %.2f K, Epot mean %.0f' % (th[:, 1].mean(), th[:, 1].std(), th[:, 2].mean()))
    R = ref100(slot)
    print('\n-- 100 ns, three packings (baseline, TFSI_N) --')
    print(R[R.method != 'full_0_100ns_compatibility_diagnostic'].pivot_table(index='method', columns='packing', values=['sigma_cNE0_signed_S_cm', 'D_Li_cm2s', 'free_Li_fraction']).to_string(float_format=lambda x: f'{x:.3e}'))
    print('\n-- long run --')
    print(C.to_string(float_format=lambda x: f'{x:.3e}'))
    q = F[F.kind == 'full'][['species', 'method', 'D_cm2s', 'loglog_beta', 'R2', 'sigma_signed_S_cm']]
    print(q.to_string(float_format=lambda x: f'{x:.3g}'))
    m = np.load(d / 'MSD_curves.npz'); t = m['lag_ns']
    for lag in [1, 10, 50, 100, 200]:
        i = np.argmin(abs(t - lag)); print(f'MSD lag {lag:>3} ns  Li {m["Li"][i]:.2f}  TFSI_N {m["TFSI_N"][i]:.2f} nm^2')
