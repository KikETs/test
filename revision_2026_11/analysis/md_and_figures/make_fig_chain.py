"""Figure: Li moves with its host chain (MSD of Li / polymer heteroatoms / chain COM; Li-chain residence)."""
import sys, json, subprocess
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
HERE = Path(__file__).resolve().parent; OUT = HERE / 'long_analysis'
SRV = 'user@<private-host>:research/iscience_extension_300ns_20261113/jobs'
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
BLUE, ORANGE, GREEN, YEL, INK, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#222222', '#7a7a7a'
jobs = sys.argv[1:]
fig, axes = plt.subplots(len(jobs), 2, figsize=(9.5, 3.4 * len(jobs)), squeeze=False)
for row, job in zip(axes, jobs):
    d = OUT / job / 'chain'; d.mkdir(parents=True, exist_ok=True)
    for f in ['msd.npz', 'residence.npz', 'summary.json']:
        subprocess.run(['scp', '-q', f'{SRV}/{job}/chain_analysis/{f}', str(d / f)], check=True)
    S = json.loads((d / 'summary.json').read_text(encoding='utf-8')); m = np.load(d / 'msd.npz'); r = np.load(d / 'residence.npz')
    t = m['lag_ns']; k = (t > 0) & (t <= t[-1] / 2)
    ax = row[0]
    for key, col, lab in [('Li', BLUE, 'Li'), ('polymer_heteroatom', ORANGE, '사슬 O·N 원자 (마디)'), ('chain_COM', GREEN, '사슬 중심')]:
        ax.plot(t[k], m[key][k], color=col, lw=2, label=lab)
    rg2 = S['Rg_nm_mean']**2
    ax.axhline(rg2, color=MUTED, lw=1, ls='--'); ax.text(t[k][0], rg2 * 1.15, f'사슬 크기 $R_g^2$ = {rg2:.1f} nm²', fontsize=7.5, color=MUTED, ha='left', va='bottom')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('시간 간격 (ns)'); ax.set_ylabel('MSD (nm²)')
    ax.set_title(f'{job}: Li와 사슬의 움직임', loc='left', fontsize=10, color=INK); ax.legend(frameon=False, loc='lower right')
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax = row[1]; kk = t <= t[-1] * 0.9
    ax.plot(t[kk], r['C_ge2'][kk], color=BLUE, lw=2, label='O·N 2개 이상 (주 기준)')
    ax.plot(t[kk], r['C_ge1'][kk], color=YEL, lw=2, ls='--', label='O·N 1개 이상')
    ax.axhline(np.exp(-1), color=MUTED, lw=1, ls=':'); ax.text(t[kk][-1] * 0.98, np.exp(-1) + 0.02, '1/e', fontsize=7.5, color=MUTED, ha='right')
    ax.set_ylim(0, 1.02); ax.set_xlabel('시간 간격 (ns)'); ax.set_ylabel('같은 사슬에 남아 있을 확률 C(t)')
    ax.set_title('Li가 처음 사슬에 머무는 정도', loc='left', fontsize=10, color=INK); ax.legend(frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig(HERE / 'figures' / 'fig_chain.png', dpi=200); print('saved')
