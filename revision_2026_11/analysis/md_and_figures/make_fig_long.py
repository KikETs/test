"""Figure: 500 ns extension check (local MSD exponent, cNE0 by fit window, cNE0 by 100 ns block)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from compare_long import ref100, OUT

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
BLUE, ORANGE, GREEN, INK, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#222222', '#7a7a7a'
jobs = sys.argv[1:]
fig, axes = plt.subplots(len(jobs), 3, figsize=(11, 3.2 * len(jobs)), squeeze=False)
for row, job in zip(axes, jobs):
    d = OUT / job; slot = job.rsplit('_p', 1)[0]
    m = np.load(d / 'MSD_curves.npz'); t = m['lag_ns']
    C = pd.read_csv(d / 'conductivity.csv'); R = ref100(slot)
    r10 = R[R.method == 'fixed_10_50ns'].sigma_cNE0_signed_S_cm.values
    # (a) local exponent
    ax = row[0]; lt = np.logspace(-1, np.log10(t[-1] * 0.5), 60)
    for sp, col, lab in [('Li', BLUE, 'Li'), ('TFSI_N', ORANGE, 'TFSI')]:
        y = np.interp(np.log(lt), np.log(t[1:]), np.log(m[sp][1:]))
        ax.plot(lt, np.gradient(y, np.log(lt)), color=col, lw=2, label=lab)
    ax.axhline(1, color=MUTED, lw=1, ls='--'); ax.axvspan(10, 50, color='#f0f0f0', zorder=0)
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')); ax.set_ylim(0.3, 1.2); ax.set_xlabel('시간 간격 (ns)'); ax.set_ylabel('MSD 국소 기울기 β')
    ax.set_title(f'{job}: 확산 여부', loc='left', fontsize=10, color=INK); ax.legend(frameon=False, loc='upper left')
    ax.text(10.5, 0.33, '기존 맞춤 구간\n10–50 ns', fontsize=7.5, color=MUTED)
    # (b) cNE0 by window
    ax = row[1]; F = C[C.scope.str.startswith('full')]
    lab = [s.replace('fixed_', '').replace('ns', '').replace('_', '–') for s in F.method]
    x = np.arange(len(F))
    ax.axhspan(r10.min(), r10.max(), color=BLUE, alpha=0.12, lw=0)
    ax.axhline(r10.mean(), color=BLUE, lw=1, ls=':')
    ax.plot(x, F.sigma_cNE0_S_cm, 'o-', color=INK, ms=6, lw=1.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5); ax.set_xlabel('맞춤 구간 (ns), 0–500 ns 궤적')
    ax.set_ylabel(r'$\sigma_{\mathrm{cNE0}}$ (S/cm)'); ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_title('맞춤 구간에 따른 이온전도도', loc='left', fontsize=10, color=INK)
    ax.text(0.02, 0.04, '파란 띠: 100 ns 세 패킹 범위 (10–50 ns)', transform=ax.transAxes, fontsize=7.5, color=MUTED)
    lo, hi = min(F.sigma_cNE0_S_cm.min(), r10.min()), max(F.sigma_cNE0_S_cm.max(), r10.max())
    ax.set_ylim(lo - 0.35 * (hi - lo), hi + 0.25 * (hi - lo))
    # (c) blocks
    ax = row[2]; B = C[C.scope.str.startswith('block') & (C.method == 'fixed_10_50ns')]
    xb = [int(s.split('_')[1]) + 50 for s in B.scope]
    ax.axhspan(r10.min(), r10.max(), color=BLUE, alpha=0.12, lw=0)
    ax.plot(xb, B.sigma_cNE0_S_cm, 'o-', color=GREEN, ms=7, lw=1.5)
    ax.set_xticks(xb); ax.set_xticklabels([f'{x-50}–{x+50}' for x in xb], fontsize=7.5)
    ax.set_xlabel('100 ns 구간'); ax.set_ylabel(r'$\sigma_{\mathrm{cNE0}}$ (S/cm)'); ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_title('시간이 지나며 바뀌는지', loc='left', fontsize=10, color=INK)
    lo, hi = min(B.sigma_cNE0_S_cm.min(), r10.min()), max(B.sigma_cNE0_S_cm.max(), r10.max())
    ax.set_ylim(lo - 0.35 * (hi - lo), hi + 0.25 * (hi - lo))
fig.tight_layout()
(Path(__file__).parent / 'figures').mkdir(exist_ok=True)
fig.savefig(Path(__file__).parent / 'figures' / 'fig_long500.png', dpi=200)
print('saved')
