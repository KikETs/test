"""Manuscript figures for the revision (English, Arial). Outputs in figures/:
  Figure6_revised.png/.tif   submitted Figure 6 with panel A replaced (endpoint audit after the reinsertion fix)
  Figure9_revised.png/.pdf   60 original candidates, three independent packings x 100 ns (static cNE0, 10-50 ns)
  Fig_budget_target.png/.pdf equal-budget routes (A) and five-target series (B)
  Fig_domain.png/.pdf        PolyBERT-space distance to the training structures
  Fig_transport_classes.png/.pdf  two transport classes (A) and Li-chain coupling (B)
  FigS_long.png/.pdf         100 ns vs 300/500 ns trajectories (SI)
Data: candidate_level_summary.csv, generator_ood_samples.csv, polybert_ad_summary.json,
long_analysis/all_long_summary.csv, endpoint_fix/*, submitted manuscript media/image6.tiff,
P4 package inputs (surrogate_training.csv, surrogate_embeddings.npy) for the training-set distances."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
SCR = Path(sys.argv[1])            # scratchpad: ms/x/word/media/image6.tiff and p4pkg/inputs
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8a86', '#e8e8e5'
BLUE, ORANGE, AQUA, RED = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#6b6b67',
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.default': 'regular'})
LOGS = r'log$_{10}$ $\sigma$ (S cm$^{-1}$)'
rng = np.random.default_rng(7)
cand = pd.read_csv(HERE / 'candidate_level_summary.csv')
cand['y'] = np.log10(cand.cNE0)
PEO = float(cand[cand.study == 'PEO'].y.iloc[0])

def panel(ax, letter):
    ax.set_title(letter, loc='left', fontweight='bold', fontsize=9, color=INK)

def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)

def save(fig, name, tif=False):
    fig.savefig(OUT / f'{name}.png', dpi=600); fig.savefig(OUT / f'{name}.pdf')
    if tif: fig.savefig(OUT / f'{name}.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)

# ---------------- Figure 9 (revised)
U = cand[cand.study == 'uniform'].copy(); U['p'] = np.log10(U.pred)
G9 = ['TT-top', 'TT-middle', 'TT-bottom', 'LT-top', 'LT-middle', 'LT-bottom']
C9 = dict(zip(G9, ['#1f5a9e', '#4f86c6', '#9ec5f4', '#c8481b', '#eb6834', '#f2b33d']))
fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 2.9))
ax = axes[0]
for i, g in enumerate(G9):
    v = U[U.group == g].y.values
    ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=22, color=C9[g], edgecolor='#333333', linewidth=0.4, zorder=3)
    ax.hlines(v.mean(), i - 0.28, i + 0.28, color=INK, lw=1.4, zorder=4)
ax.axhline(PEO, color=MUTED, lw=0.7, ls=':'); ax.text(5.45, PEO + 0.05, 'PEO', ha='right', va='bottom', fontsize=6, color=INK2)
ax.set_xticks(range(6)); ax.set_xticklabels(G9, rotation=25, ha='right')
ax.set_ylabel('GROMACS static cNE0, ' + LOGS); ax.set_ylim(-6.0, -2.4); grid(ax)
panel(ax, 'A')
ax = axes[1]
for g in G9:
    s = U[U.group == g]
    ax.scatter(s.p, s.y, s=22, color=C9[g], edgecolor='#333333', linewidth=0.4, label=g, zorder=3)
ax.plot([-6, -2.4], [-6, -2.4], ls='--', color=MUTED, lw=0.8, zorder=1)
ax.set_xlim(-6.0, -2.4); ax.set_ylim(-6.0, -2.4); ax.set_aspect('equal'); grid(ax, 'both')
ax.set_xlabel('PolyBERT-Ridge predicted ' + LOGS); ax.set_ylabel('GROMACS static cNE0, ' + LOGS)
ax.legend(ncol=2, frameon=False, fontsize=6, loc='lower right', handletextpad=0.2, columnspacing=0.8)
panel(ax, 'B')
fig.tight_layout(w_pad=2.5); save(fig, 'Figure9_revised')

# ---------------- Figure 6 (revised): new panel A pasted into the submitted figure
EF = HERE / 'endpoint_fix'
go = json.loads((EF / 'corpus_orig' / 'graph_audit.json').read_text())['all']
gf = json.loads((EF / 'corpus_fixed' / 'graph_audit.json').read_text())['all']
acc = [json.loads((EF / d / 'metrics.json').read_text())['endpoint_pair_accuracy'] for d in ['eval_fixed', 'eval_fixed_s1', 'eval_fixed_s2']]
N = 20000; TEAL, TEAL_L, GREY = '#1a9988', '#9fd6cf', '#d0d0d0'
with plt.rc_context({'font.size': 7.5}):
    fig, ax = plt.subplots(figsize=(2.25, 1.75))
    rows = [('Submitted', [(go['graph_identical'], TEAL), (go['graph_changed'] + go['rdkit_parse_failed'], TEAL_L), (N - go['n'], GREY)]),
            ('Corrected', [(gf['graph_identical'], TEAL), (0, TEAL_L), (N - gf['n'], GREY)])]
    for y, (lab, segs) in zip([1, 0], rows):
        left = 0
        for n, col in segs:
            if n == 0: continue
            f = n / N * 100
            ax.barh(y, f, left=left, color=col, edgecolor='white', height=0.55, hatch='////' if col == TEAL_L else None)
            if f > 30: ax.text(left + f / 2, y, f'{f:.1f}%', ha='center', va='center', fontsize=6.5, color='white' if col == TEAL else INK)
            left += f
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 100); ax.set_ylim(-0.75, 1.75)
    ax.set_xlabel('Share of 20,000 PI1M structures (%)', fontsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TEAL, label='accepted, graph preserved'), Patch(facecolor=TEAL_L, hatch='////', edgecolor='white', label='accepted, graph changed'),
                       Patch(color=GREY, label='excluded')], frameon=False, fontsize=5.6, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=2,
              handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
    ax.text(99, -0.5, f'test endpoint-pair accuracy\n{min(acc):.3f}–{max(acc):.3f} (n = 1,978, 3 seeds)', ha='right', va='center', fontsize=5.6, color=INK)
    fig.subplots_adjust(left=0.27, right=0.93, bottom=0.24, top=0.98)
    fig.savefig(OUT / 'fig6A_panel.png', dpi=600); plt.close(fig)
old = Image.open(SCR / 'ms' / 'x' / 'word' / 'media' / 'image6.tiff').convert('RGB')     # 3720 x 3480, 600 dpi
pa = Image.open(OUT / 'fig6A_panel.png').convert('RGB')                                   # 1350 x 1050
from PIL import ImageDraw, ImageFont
d = ImageDraw.Draw(old)
d.rectangle([0, 60, 1345, 1260], fill='white')            # submitted panel A (left of panel B tick labels)
# strip x 1345-1475 still holds the right end of the old bar/axis; keep only the 'Ca' of the panel-B label there
strip = np.array(old.crop((1345, 60, 1475, 1260)))
keep = np.zeros(strip.shape[:2], bool); keep[680 - 60:760 - 60, :] = True
dark = strip.sum(axis=2) < 300
strip[~(keep & dark)] = 255
band = dark[680 - 60:760 - 60]
strip[:, band.mean(axis=0) > 0.9] = 255             # the old bar's right border crossing the label
old.paste(Image.fromarray(strip), (1345, 60))
old.paste(pa, (0, 170))
font = ImageFont.truetype('arialbd.ttf', 92)
d.text((205, 150), 'A', fill='black', font=font)
old.save(OUT / 'Figure6_revised.png', dpi=(600, 600)); old.save(OUT / 'Figure6_revised.tif', dpi=(600, 600), compression='tiff_lzw')

# ---------------- Equal-budget routes and five-target series
A4 = cand[cand.study == 'P4'].copy(); B5 = cand[cand.study == 'P5'].copy()
fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 2.7), gridspec_kw={'width_ratios': [1.1, 1]})
ax = axes[1]   # panel B: equal-budget routes (panel A, the five-target series, is cited first in the Results)
routes = [('TT', 'Top-tail\nconditioned'), ('LT', 'Lower-target\nconditioned'), ('unconditional', 'Unconditioned'), ('library', 'Library\nscreening')]
for i, (g, lab) in enumerate(routes):
    s = A4[A4.group == g]; bad = s['flags'].fillna('').str.contains('O-O|S-O').values
    x = i + rng.uniform(-0.13, 0.13, len(s))
    ax.scatter(x[~bad], s.y[~bad], s=24, color=BLUE, edgecolor='white', linewidth=0.5, zorder=3)
    ax.scatter(x[bad], s.y[bad], s=24, facecolor='white', edgecolor=RED, linewidth=1.1, zorder=3)
    ax.hlines(s.y.median(), i - 0.27, i + 0.27, color=INK, lw=1.4, zorder=4)
ax.axhline(-4, color=MUTED, lw=0.7, ls='--'); ax.text(-0.38, -3.96, '10$^{-4}$ S cm$^{-1}$', ha='left', va='bottom', fontsize=6, color=INK2)
ax.axhline(PEO, color=MUTED, lw=0.7, ls=':'); ax.text(0.5, PEO + 0.04, 'PEO', ha='center', va='bottom', fontsize=6, color=INK2)
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in routes]); ax.set_ylabel('MD static cNE0, ' + LOGS); grid(ax)
ax.scatter([], [], s=24, color=BLUE, label='candidate (mean of 3 packings)')
ax.scatter([], [], s=24, facecolor='white', edgecolor=RED, linewidth=1.1, label='contains O–O or S–O bond')
ax.legend(frameon=False, fontsize=6, loc='lower right'); panel(ax, 'B')
ax = axes[0]
order = ['T01', 'T02', 'T03', 'T04', 'T05']; tg = B5.groupby('group').target.first().reindex(order)
for i, g in enumerate(order):
    v = B5[B5.group == g].y.values
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=24, color=BLUE, edgecolor='white', linewidth=0.5, zorder=3)
    ax.hlines(np.median(v), i - 0.25, i + 0.25, color=INK, lw=1.4, zorder=4)
ax.plot(range(5), np.log10(tg.values), marker='D', ms=3.5, color=ORANGE, lw=1.0, zorder=2, label='requested target')
ax.axhline(PEO, color=MUTED, lw=0.7, ls=':'); ax.text(4.45, PEO + 0.04, 'PEO', ha='right', va='bottom', fontsize=6, color=INK2)
ax.set_xticks(range(5)); ax.set_xticklabels([f'{t:.1e}'.replace('e-0', '×10$^{-') + '}$' for t in tg.values])
ax.set_xlabel('Target conductivity (S cm$^{-1}$)'); ax.set_ylabel('MD static cNE0, ' + LOGS); grid(ax)
ax.legend(frameon=False, fontsize=6, loc='upper left'); panel(ax, 'A')
fig.tight_layout(w_pad=2.0); save(fig, 'Fig_budget_target')

# ---------------- Applicability domain
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
thr = json.load(open(HERE / 'polybert_ad_summary.json'))['thr95_knn5']
tr = pd.read_csv(SCR / 'p4pkg' / 'inputs' / 'surrogate_training.csv')
X = StandardScaler().fit_transform(np.load(SCR / 'p4pkg' / 'inputs' / 'surrogate_embeddings.npy').astype(float))
dtr = np.zeros(len(X))
for f in sorted(tr.fold.unique()):
    te = tr.fold.values == f
    dtr[te] = NearestNeighbors(n_neighbors=5).fit(X[~te]).kneighbors(X[te])[0].mean(axis=1)
Gd = pd.read_csv(HERE / 'generator_ood_samples.csv')
sets = [('Training\nstructures', dtr, '#b9b8b2')] + [(lab, Gd[Gd.set == k].d_emb.values, c) for k, lab, c in [
    ('TransCVAE (SELFIES-PSMILES) low', 'TransCVAE\nlower target', BLUE), ('TransCVAE (SELFIES-PSMILES) high', 'TransCVAE\ntop-tail target', BLUE),
    ('minGPT low', 'minGPT\nlower target', ORANGE), ('minGPT high', 'minGPT\ntop-tail target', ORANGE)]]
fig, ax = plt.subplots(figsize=(85 / 25.4, 2.5))
bp = ax.boxplot([s[1] for s in sets], widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=1.4),
                whiskerprops=dict(color=INK2, lw=0.7), capprops=dict(color=INK2, lw=0.7), boxprops=dict(edgecolor=INK2, lw=0.7))
for b, s in zip(bp['boxes'], sets): b.set_facecolor(s[2])
ax.axhline(thr, color=INK2, ls=':', lw=0.8); ax.text(1.5, thr - 0.6, f'95% of training structures\nlie within {thr:.1f}', fontsize=5.8, color=INK2, va='top')
ax.set_xticks(range(1, 6)); ax.set_xticklabels([s[0] for s in sets], fontsize=6)
ax.set_ylabel('Distance to training structures\n(PolyBERT embedding, 5-NN mean)'); ax.set_ylim(0, 45); grid(ax)
fig.tight_layout(); save(fig, 'Fig_domain')

# ---------------- Two transport classes and Li-chain coupling
allc = cand[cand.study.isin(['uniform', 'P4', 'P5'])].dropna(subset=['DLi', 'freeLi'])
T = pd.read_csv(HERE / 'long_analysis' / 'all_long_summary.csv')
bound = T.groupby('system').C100.mean() > 0.5
fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 2.8))
ax = axes[0]; hi = allc.cNE0 >= 5e-4
ax.scatter(allc.freeLi[~hi], np.log10(allc.DLi[~hi]), s=14, color='#c4c3bd', edgecolor='white', linewidth=0.4, label='σ < 5×10$^{-4}$ S cm$^{-1}$', zorder=2)
ax.scatter(allc.freeLi[hi], np.log10(allc.DLi[hi]), s=24, color=BLUE, edgecolor='white', linewidth=0.5, label='σ ≥ 5×10$^{-4}$ S cm$^{-1}$', zorder=3)
pe = cand[cand.study == 'PEO'].iloc[0]
ax.scatter([pe.freeLi], [np.log10(pe.DLi)], s=60, marker='*', color=ORANGE, edgecolor='white', linewidth=0.5, label='PEO', zorder=4)
ax.annotate('short, carbonyl- or oxygen-dense units:\nLi mostly paired but fast', xy=(0.45, -6.45), xytext=(0.02, -5.85), fontsize=6, color=INK2,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
ax.annotate('ether-rich chains:\nLi dissociated, moves with chain', xy=(0.95, -7.5), xytext=(0.45, -9.3), fontsize=6, color=INK2,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
ax.set_xlabel('Free Li fraction'); ax.set_ylabel(r'Li diffusion coefficient, log$_{10}$ D (cm$^2$ s$^{-1}$)')
ax.set_xlim(0, 1.03); ax.set_ylim(-9.55, -5.5); grid(ax, 'both'); ax.legend(frameon=False, fontsize=6, loc='upper right'); panel(ax, 'A')
ax = axes[1]
for flag, col, lab in [(True, BLUE, 'Li moves with its chain'), (False, ORANGE, 'Li moves independently')]:
    s = T[T.system.map(bound) == flag]
    ax.scatter(s.C100, s.Li_over_seg, s=24, color=col, edgecolor='white', linewidth=0.5, label=lab, zorder=3)
ax.set_yscale('log'); ax.axhline(1, color=MUTED, lw=0.7, ls='--')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
for name, lab in [('Traj_920003', '920003'), ('unconditional_06', 'unconditional_06')]:
    r = T[T.system == name].iloc[0]; ax.annotate(lab, (r.C100, r.Li_over_seg), xytext=(5, 3), textcoords='offset points', fontsize=6, color=INK)
ax.text(0.5, 2.0, 'PEO, TT_06, library_06,\nP5_T05_04, 910001', fontsize=6, color=INK2)
ax.set_xlabel('Fraction of Li on the same chain after 100 ns, C(100 ns)'); ax.set_ylabel(r'D$_{Li}$ / D$_{chain\ O,N}$')
grid(ax, 'both'); ax.legend(frameon=False, fontsize=6, loc='upper right'); panel(ax, 'B')
fig.tight_layout(w_pad=2.5); save(fig, 'Fig_transport_classes')

# ---------------- SI: 100 ns vs long trajectories
NAME = {'PEO_01': 'PEO', 'TT_06': 'TT_06', 'library_06': 'library_06', 'unconditional_06': 'unconditional_06',
        'P5_T05_04': 'P5_T05_04', 'Traj_910001': '910001', 'Traj_920003': '920003'}
order = T.groupby('system').s100.mean().sort_values().index
fig, ax = plt.subplots(figsize=(120 / 25.4, 2.6))
for i, s in enumerate(order):
    sub = T[T.system == s].sort_values('packing'); off = np.linspace(-0.18, 0.18, len(sub)) if len(sub) > 1 else [0]
    for o, (_, r) in zip(off, sub.iterrows()):
        ax.plot([r.s100 * 1e3, r.s50_150 * 1e3], [i + o, i + o], color='#b8b8b8', lw=0.9, zorder=1)
        ax.scatter(r.s100 * 1e3, i + o, s=22, facecolor='white', edgecolor=BLUE, lw=1.1, zorder=3)
        ax.scatter(r.s50_150 * 1e3, i + o, s=22, color=ORANGE, edgecolor='white', lw=0.5, zorder=3)
ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[s] for s in order])
ax.set_xscale('log'); ax.set_xlim(0.6, 2.8)
ax.xaxis.set_major_locator(plt.FixedLocator([0.7, 1, 1.5, 2, 2.5])); ax.xaxis.set_minor_locator(plt.NullLocator())
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
ax.set_xlabel(r'Static cNE0 conductivity (10$^{-3}$ S cm$^{-1}$)'); grid(ax, 'x')
ax.scatter([], [], s=22, facecolor='white', edgecolor=BLUE, lw=1.1, label='100 ns trajectory (fit 10–50 ns)')
ax.scatter([], [], s=22, color=ORANGE, label='300/500 ns trajectory (fit 50–150 ns)')
ax.legend(frameon=False, fontsize=6, loc='lower right')
fig.tight_layout(); save(fig, 'FigS_long')
print('done')
