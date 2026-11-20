"""New Figure 8: production settings and force field in the reference comparison (26 rebuilt references).
Input: reference_rerun/ref_rerun_values.csv (compare_ref_rerun.py). Output: figures/Figure8_reference_rerun.{pdf,png,tif}.
Colors: categorical slots 1-3 of the validated reference palette (dataviz palette.md), with marker shape as a
second encoding so the strata stay distinguishable without color (CVD, grayscale print)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
V = pd.read_csv(HERE / 'ref_rerun_values.csv')
assert len(V) == 26 and V[['x', 'ya', 'yb']].notna().all().all()

INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8a86', '#e8e8e5'
STRATA = [('top', 'Highest stratum (n = 9)', '#2a78d6', 'o'),
          ('middle', 'Middle stratum (n = 9)', '#eb6834', 's'),
          ('bottom', 'Lowest stratum (n = 8)', '#1baf7a', '^')]
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#6b6b67',
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.default': 'regular'})

fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 3.05))
lims = (-5.5, -2.1)
def frame(ax, xlabel, ylabel):
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect('equal')
    ticks = np.arange(-5.5, -2.0, 0.5)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.plot(lims, lims, ls='--', lw=0.8, color=MUTED, zorder=1)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

def points(ax, xcol, ycol):
    for key, label, color, marker in STRATA:
        s = V[V.sample_group == key]
        ax.scatter(s[xcol], s[ycol], s=26, marker=marker, color=color, edgecolor='white', linewidth=0.6,
                   label=label, zorder=3)

# Panel A: uniform protocol vs original HTP-MD labels
ax = axes[0]
frame(ax, r'Original HTP-MD label, log$_{10}$ $\sigma$ (S cm$^{-1}$)',
      r'GROMACS/GAFF2, uniform protocol, log$_{10}$ $\sigma$ (S cm$^{-1}$)')
ax.axvline(-4, color=MUTED, lw=0.5, ls=':', zorder=1); ax.axhline(-4, color=MUTED, lw=0.5, ls=':', zorder=1)
points(ax, 'x', 'ya')
rho_a = spearmanr(V.x, V.ya).correlation
thr = int(((V.x >= -4) == (V.ya >= -4)).sum())
ax.text(0.04, 0.96, f'Spearman ρ = {rho_a:.2f}\n{thr} of 26 agree at the\n10$^{{-4}}$ S cm$^{{-1}}$ threshold',
        transform=ax.transAxes, va='top', ha='left', color=INK, fontsize=6.5, linespacing=1.4)
ax.text(-3.62, -3.52, 'y = x', color=MUTED, fontsize=6, ha='center', va='center', rotation=45)
ax.legend(loc='lower right', frameon=False, fontsize=6.2, handletextpad=0.2, borderaxespad=0.2)
ax.set_title('A', loc='left', fontweight='bold', fontsize=9, color=INK)

# Panel B: same starting structures, original settings vs uniform protocol
ax = axes[1]
frame(ax, r'Original settings, log$_{10}$ $\sigma$ (S cm$^{-1}$)',
      r'Uniform protocol, log$_{10}$ $\sigma$ (S cm$^{-1}$)')
points(ax, 'yb', 'ya')
d = V.ya - V.yb
rho_b = spearmanr(V.ya, V.yb).correlation
ax.text(0.04, 0.96, f'Median difference −{abs(d.median()):.2f} log$_{{10}}$ units\n'
        f'{int((d < 0).sum())} of 26 lower under\nthe uniform protocol\nSpearman ρ = {rho_b:.2f}',
        transform=ax.transAxes, va='top', ha='left', color=INK, fontsize=6.5, linespacing=1.4)
ax.text(0.97, 0.04, 'Original: 2 fs, Nose–Hoover, 50 ns\nUniform: 1 fs, V-rescale, 100 ns',
        transform=ax.transAxes, va='bottom', ha='right', color=INK2, fontsize=6, linespacing=1.4)
ax.text(-3.62, -3.52, 'y = x', color=MUTED, fontsize=6, ha='center', va='center', rotation=45)
ax.set_title('B', loc='left', fontweight='bold', fontsize=9, color=INK)

fig.tight_layout(w_pad=2.0)
for ext, kw in [('pdf', {}), ('png', {'dpi': 600}), ('tif', {'dpi': 600, 'pil_kwargs': {'compression': 'tiff_lzw'}})]:
    fig.savefig(OUT / f'Figure8_reference_rerun.{ext}', **kw)
print('rho_a %.3f thr %d rho_b %.3f median d %.3f lower %d' % (rho_a, thr, rho_b, d.median(), (d < 0).sum()))
