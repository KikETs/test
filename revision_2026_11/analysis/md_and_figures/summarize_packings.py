"""Three-packing summary: 100 ns values vs extended (300/500 ns) values, plus Li-chain metrics; figure."""
import json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_long import ref100, fetch, OUT, SRV

HERE = Path(__file__).resolve().parent
SYS = {'PEO_01': 'PEO_01 (기준)', 'TT_06': 'TT_06 (생성 후보)'}
rows = []
for slot in SYS:
    R = ref100(slot)
    for p in (1, 2, 3):
        job = f'{slot}_p{p}'; d = fetch(job)
        cd = d / 'chain'; cd.mkdir(exist_ok=True)
        for f in ['msd.npz', 'residence.npz', 'summary.json']:
            subprocess.run(['scp', '-q', f'{SRV}/{job}/chain_analysis/{f}', str(cd / f)], check=True)
        C = pd.read_csv(d / 'conductivity.csv'); F = pd.read_csv(d / 'transport_fits.csv')
        S = json.loads((d / 'summary.json').read_text(encoding='utf-8')); CS = json.loads((cd / 'summary.json').read_text(encoding='utf-8'))
        m = np.load(cd / 'msd.npz'); t = m['lag_ns']; q = (t >= 50) & (t <= 150)
        r = R[(R.packing == p) & (R.method == 'fixed_10_50ns')].iloc[0]
        full = C[C.scope.str.startswith('full')].set_index('method')
        beta = F[(F.kind == 'full') & (F.species == 'Li')].set_index('method').loglog_beta
        rows.append({'system': slot, 'packing': p, 'length_ns': S['trajectory_ns'],
                     'sigma_100ns_10_50': r.sigma_cNE0_signed_S_cm,
                     'sigma_10_50': full.loc['fixed_10_50ns', 'sigma_cNE0_S_cm'], 'sigma_20_100': full.loc['fixed_20_100ns', 'sigma_cNE0_S_cm'],
                     'sigma_50_150': full.loc['fixed_50_150ns', 'sigma_cNE0_S_cm'],
                     'DLi_100ns_10_50': r.D_Li_cm2s, 'DLi_50_150': full.loc['fixed_50_150ns', 'D_Li_cm2s'],
                     'DTFSI_50_150': full.loc['fixed_50_150ns', 'D_TFSI_N_cm2s'],
                     'beta_Li_10_50': beta['fixed_10_50ns'], 'beta_Li_50_150': beta['fixed_50_150ns'],
                     'free_Li': full.loc['fixed_10_50ns', 'free_Li_fraction'],
                     'chain_C100': CS['C_intermittent_at_ns']['100'], 'chain_single_frac': CS['chains_per_Li_fraction']['1'],
                     'D_chainCOM_50_150': np.polyfit(t[q], m['chain_COM'][q], 1)[0] / 6e5,
                     'D_Li_over_D_seg_50_150': np.polyfit(t[q], m['Li'][q], 1)[0] / np.polyfit(t[q], m['polymer_heteroatom'][q], 1)[0]})
T = pd.DataFrame(rows)
T['dlog_50_150_vs_100ns'] = np.log10(T.sigma_50_150 / T.sigma_100ns_10_50)
T['tplus_50_150'] = T.DLi_50_150 / (T.DLi_50_150 + T.DTFSI_50_150)
T.to_csv(HERE / 'long_analysis' / 'packing_summary.csv', index=False)
pd.set_option('display.width', 250)
print(T.to_string(float_format=lambda x: f'{x:.3g}'))
g = T.groupby('system')
print('\nmean sigma: 100ns', g.sigma_100ns_10_50.mean().to_dict(), '\n 50-150', g.sigma_50_150.mean().to_dict())
print('mean dlog', g.dlog_50_150_vs_100ns.mean().round(3).to_dict(), 'ratio TT/PEO 100ns %.3f long %.3f' % (
    g.sigma_100ns_10_50.mean()['TT_06'] / g.sigma_100ns_10_50.mean()['PEO_01'], g.sigma_50_150.mean()['TT_06'] / g.sigma_50_150.mean()['PEO_01']))

# figure: sigma by analysis, per packing
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
COL = {1: '#2a78d6', 2: '#eb6834', 3: '#1baf7a'}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
labels = ['100 ns 궤적\n10–50 ns', '긴 궤적\n10–50 ns', '긴 궤적\n20–100 ns', '긴 궤적\n50–150 ns']
for ax, slot in zip(axes, SYS):
    for _, r in T[T.system == slot].iterrows():
        y = [r.sigma_100ns_10_50, r.sigma_10_50, r.sigma_20_100, r.sigma_50_150]
        ax.plot(range(4), y, 'o-', color=COL[r.packing], lw=2, ms=7, label=f'패킹 {r.packing} ({r.length_ns:.0f} ns)')
    ax.set_yscale('log'); ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(SYS[slot], loc='left', fontsize=10, color='#222222'); ax.legend(frameon=False, fontsize=8, loc='lower left')
axes[0].set_ylabel(r'$\sigma_{\mathrm{cNE0}}$ (10$^{-3}$ S/cm)')
axes[0].set_ylim(5e-4, 2e-3)
for a in axes:
    a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([5e-4, 7e-4, 1e-3, 1.5e-3, 2e-3])); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v*1e3:g}'))
fig.tight_layout(); fig.savefig(HERE / 'figures' / 'fig_packings_long.png', dpi=200); print('saved')
