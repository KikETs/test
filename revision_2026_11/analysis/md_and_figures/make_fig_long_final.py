"""Final report figures for the 300/500 ns extension (all 7 systems, 19 trajectories)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mt

HERE = Path(__file__).resolve().parent
T = pd.read_csv(HERE / 'long_analysis' / 'all_long_summary.csv')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#222222', '#7a7a7a'
NAME = {'PEO_01': 'PEO (기준)', 'TT_06': 'TT_06 (높은 목표값)', 'library_06': 'library_06 (구조 모음)',
        'unconditional_06': 'unconditional_06 (목표값 없음)', 'P5_T05_04': 'P5_T05_04 (가장 높은 단계)',
        'Traj_910001': '910001 (기존 TT-top)', 'Traj_920003': '920003 (기존 LT-top)'}
bound = T.groupby('system').C100.mean() > 0.5

# Figure A: 100 ns vs long trajectory, per packing
order = T.groupby('system').s100.mean().sort_values().index
fig, ax = plt.subplots(figsize=(8.2, 3.9))
peo = T[T.system == 'PEO_01'].s100.mean()
ax.axvline(peo * 1e3, color=MUTED, lw=1, ls=':'); ax.text(peo * 1e3 * 1.01, len(order) - 0.45, 'PEO 100 ns', fontsize=7.5, color=MUTED)
for i, s in enumerate(order):
    sub = T[T.system == s].sort_values('packing'); off = np.linspace(-0.18, 0.18, len(sub)) if len(sub) > 1 else [0]
    for o, (_, r) in zip(off, sub.iterrows()):
        ax.plot([r.s100 * 1e3, r.s50_150 * 1e3], [i + o, i + o], color='#b8b8b8', lw=1.2, zorder=1)
        ax.scatter(r.s100 * 1e3, i + o, s=40, facecolor='white', edgecolor=BLUE, lw=1.6, zorder=3)
        ax.scatter(r.s50_150 * 1e3, i + o, s=40, color=ORANGE, zorder=3, edgecolor='white', lw=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[s] for s in order], fontsize=8.5)
ax.set_xscale('log'); ax.set_xlim(0.6, 2.8)
ax.xaxis.set_major_locator(mt.FixedLocator([0.7, 1, 1.5, 2, 2.5])); ax.xaxis.set_minor_locator(mt.NullLocator())
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
ax.set_xlabel(r'$\sigma_{\mathrm{cNE0}}$ (10$^{-3}$ S/cm)'); ax.grid(axis='y', visible=False)
ax.scatter([], [], s=40, facecolor='white', edgecolor=BLUE, lw=1.6, label='100 ns 궤적 (10–50 ns 맞춤)')
ax.scatter([], [], s=40, color=ORANGE, label='300/500 ns 궤적 (50–150 ns 맞춤)')
ax.legend(frameon=False, loc='lower right', fontsize=8)
fig.tight_layout(); fig.savefig(HERE / 'figures' / 'fig_long_all.png', dpi=200); plt.close(fig)

# Figure B: two kinds of Li transport
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
for k, (ax, (x, y, xl, yl)) in enumerate(zip(axes, [('C100', 'Li_over_seg', '100 ns 뒤에도 같은 사슬에 붙어 있을 확률 C(100 ns)', 'Li 확산계수 / 사슬 O·N 원자 확산계수'),
                                                    ('bLi50_150', 'dlog', 'Li MSD 기울기 β (50–150 ns)', '긴 궤적 전도도 변화 (log, 100 ns 기준)')])):
    for flag, col, lab in [(True, BLUE, '사슬에 묶여 움직이는 Li'), (False, ORANGE, '사슬에서 떨어져 움직이는 Li')]:
        sub = T[T.system.map(bound) == flag]
        ax.scatter(sub[x], sub[y], s=46, color=col, edgecolor='white', lw=0.8, label=lab, zorder=3)
    if k == 0:
        ax.set_yscale('log'); ax.axhline(1, color=MUTED, lw=1, ls='--'); ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
        for s in ['Traj_920003', 'unconditional_06']:
            r = T[T.system == s].iloc[0]; ax.annotate(NAME[s].split(' ')[0], (r[x], r[y]), xytext=(6, 4), textcoords='offset points', fontsize=7.5, color=INK)
        ax.text(0.5, 2.0, 'PEO, TT_06, library_06,\nP5_T05_04, 910001', fontsize=7.5, color=INK)
        ax.legend(frameon=False, loc='upper right', fontsize=8)
    else:
        ax.axhline(0, color=MUTED, lw=1, ls='--'); ax.axvline(1, color=MUTED, lw=1, ls=':')
        ax.set_ylim(-0.12, 0.08)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
axes[0].set_title('Li가 사슬과 함께 움직이는 정도', loc='left', fontsize=10, color=INK)
axes[1].set_title('β가 1에 가까우면 100 ns 값이 그대로', loc='left', fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(HERE / 'figures' / 'fig_li_chain.png', dpi=200)
print('saved')
