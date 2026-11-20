"""Figures for the advisor report (static PNG, 200 dpi)."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = sys.argv[1]  # scratchpad dir holding P.pkl, agg.pkl
OUT = os.path.join(HERE, 'figures'); os.makedirs(OUT, exist_ok=True)

font_manager.fontManager.addfont(r'C:\Windows\Fonts\malgun.ttf')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e5e1', 'grid.linewidth': 0.6,
                     'figure.facecolor': 'white', 'axes.facecolor': '#fcfcfb'})
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK2 = '#52514e'

P = pd.read_pickle(os.path.join(SCR, 'P.pkl'))
cand = pd.read_csv(os.path.join(HERE, 'candidate_level_summary.csv'))
PEO = cand[cand.study == 'PEO'].cNE0.iloc[0]
rng = np.random.default_rng(7)

# ---------- Figure 1: packing reproducibility
fig, ax = plt.subplots(figsize=(3.6, 3.4))
studies = [('uniform', '기존 후보 60개', C[0]), ('P4', '같은 예산 비교 24개', C[1]), ('P5', '목표값 단계 20개', C[2])]
for st, lab, col in studies:
    d = P[P.study == st].pivot_table(index='slot_id', columns='packing', values='l_cNE0')
    x = np.concatenate([d[1].values, d[1].values]); y = np.concatenate([d[2].values, d[3].values])
    ax.scatter(x, y, s=16, color=col, alpha=0.85, edgecolor='white', linewidth=0.6, label=lab, zorder=3)
lim = [-6.3, -2.1]
ax.plot(lim, lim, ls='--', color=INK2, lw=1, zorder=2)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('첫 번째 구조의 전도도 (log$_{10}$ S/cm)'); ax.set_ylabel('새로 쌓은 구조의 전도도 (log$_{10}$ S/cm)')
ax.legend(frameon=False, loc='upper left', fontsize=8)
ax.text(-2.25, -5.95, '같은 후보, 다른 시작 구조\n순위 상관 0.99', ha='right', va='bottom', fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_packing.png'), dpi=200); plt.close(fig)

# ---------- Figure 2: P5 target response
B = cand[cand.study == 'P5'].copy()
order = ['T01', 'T02', 'T03', 'T04', 'T05']
tg = B.groupby('group').target.first().reindex(order)
fig, ax = plt.subplots(figsize=(4.4, 3.2))
for i, g in enumerate(order):
    v = B[B.group == g].l_cNE0.values
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=36, color=C[0], edgecolor='white', linewidth=0.8, zorder=3)
    ax.hlines(np.median(v), i - 0.25, i + 0.25, color='#0b0b0b', lw=2, zorder=4)
ax.plot(range(5), np.log10(tg.values), marker='D', ms=5, color=C[1], lw=1.5, zorder=2, label='요청한 목표 전도도')
ax.axhline(np.log10(PEO), color=INK2, ls=':', lw=1)
ax.text(4.45, np.log10(PEO) + 0.06, 'PEO', ha='right', va='bottom', fontsize=8, color=INK2)
ax.set_xticks(range(5)); ax.set_xticklabels([f'{g}\n{t:.1e}' for g, t in zip(order, tg.values)], fontsize=8)
ax.set_xlabel('생성 모델에 넣은 목표값 (S/cm)'); ax.set_ylabel('MD 전도도 (log$_{10}$ S/cm)')
ax.scatter([], [], s=36, color=C[0], label='후보 하나 (구조 3개 평균)')
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, 0.92), fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_target.png'), dpi=200); plt.close(fig)

# ---------- Figure 3: P4 arms
A = cand[cand.study == 'P4'].copy()
arms = [('LT', '낮은 목표값'), ('TT', '높은 목표값'), ('unconditional', '조건 없는 생성'), ('library', '기존 라이브러리')]
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for i, (a, lab) in enumerate(arms):
    d = A[A.group == a]
    bad = d['flags'].fillna('').str.contains('O-O|S-O')
    x = i + rng.uniform(-0.13, 0.13, len(d))
    ax.scatter(x[~bad.values], d.l_cNE0[~bad], s=38, color=C[0], edgecolor='white', linewidth=0.8, zorder=3)
    ax.scatter(x[bad.values], d.l_cNE0[bad], s=44, facecolor='white', edgecolor=C[7], linewidth=1.6, marker='o', zorder=3)
    ax.hlines(np.median(d.l_cNE0), i - 0.25, i + 0.25, color='#0b0b0b', lw=2, zorder=4)
ax.axhline(-4, color=C[1], ls='--', lw=1); ax.text(3.45, -3.95, '10$^{-4}$ S/cm 기준', ha='right', va='bottom', fontsize=8, color=INK2)
ax.axhline(np.log10(PEO), color=INK2, ls=':', lw=1); ax.text(3.45, np.log10(PEO) + 0.05, 'PEO', ha='right', va='bottom', fontsize=8, color=INK2)
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in arms], fontsize=8)
ax.set_ylabel('MD 전도도 (log$_{10}$ S/cm)')
ax.scatter([], [], s=38, color=C[0], label='후보 (구조 3개 평균)')
ax.scatter([], [], s=44, facecolor='white', edgecolor=C[7], linewidth=1.6, label='O–O 또는 S–O 결합 포함')
ax.legend(frameon=False, loc='lower right', fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_budget.png'), dpi=200); plt.close(fig)

# ---------- Figure 4: two transport patterns
allc = cand[cand.study.isin(['uniform', 'P4', 'P5'])].dropna(subset=['DLi', 'freeLi'])
fig, ax = plt.subplots(figsize=(4.4, 3.4))
hi = allc.cNE0 >= 5e-4
ax.scatter(allc.freeLi[~hi], np.log10(allc.DLi[~hi]), s=20, color='#b9b8b2', edgecolor='white', linewidth=0.5, label='5×10$^{-4}$ S/cm 미만', zorder=2)
ax.scatter(allc.freeLi[hi], np.log10(allc.DLi[hi]), s=34, color=C[0], edgecolor='white', linewidth=0.8, label='5×10$^{-4}$ S/cm 이상', zorder=3)
pe = cand[cand.study == 'PEO'].iloc[0]
ax.scatter([pe.freeLi], [np.log10(pe.DLi)], s=70, marker='*', color=C[1], edgecolor='white', linewidth=0.6, label='PEO', zorder=4)
ax.annotate('짧은 반복단위·카보닐 많은 구조\n(묶여 있어도 빨리 움직임)', xy=(0.45, -6.45), xytext=(0.02, -5.95), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
ax.annotate('에테르 사슬 구조\n(잘 풀려 있고 천천히 움직임)', xy=(0.95, -7.5), xytext=(0.47, -9.35), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
ax.set_xlabel('짝이온과 떨어져 있는 Li 비율'); ax.set_ylabel('Li 확산계수 (log$_{10}$ cm$^2$/s)')
ax.set_xlim(0, 1.03); ax.set_ylim(-9.55, -5.55)
ax.legend(frameon=False, loc='upper right', fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_regimes.png'), dpi=200); plt.close(fig)
# ---------- Figure: legacy old (manuscript, 50 ns velocity replicas) vs new (100 ns, 3 packings)
Lg = pd.read_csv(os.path.join(HERE, 'legacy_old_vs_new_60.csv'))
fig, ax = plt.subplots(figsize=(3.8, 3.5))
for nh, lab, col, mk in [(False, '원래 v-rescale·1 fs로 돌린 후보 (40개)', C[0], 'o'), (True, '원래 Nose–Hoover·2 fs로 돌린 후보 (20개)', C[1], 's')]:
    d = Lg[Lg.proto.str.startswith('NH') == nh]
    ax.scatter(d.old_mean, d.new_mean, s=24, marker=mk, color=col, edgecolor='white', linewidth=0.6, label=lab, zorder=3)
lim = [-6.0, -2.2]
ax.plot(lim, lim, ls='--', color=INK2, lw=1, zorder=2)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('원고 값: 50 ns, 속도만 바꾼 3회 (log$_{10}$ S/cm)'); ax.set_ylabel('새 값: 100 ns, 시작 구조 3개 (log$_{10}$ S/cm)')
ax.legend(frameon=False, loc='upper left', fontsize=7.5)
p = Lg.loc[Lg.id == 920003].iloc[0]
ax.annotate('920003', xy=(p.old_mean, p.new_mean), xytext=(p.old_mean - 0.15, p.new_mean - 0.55), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_legacy.png'), dpi=200); plt.close(fig)

# ---------- Figure: applicability domain in PolyBERT space + predicted vs MD
AD = pd.read_csv(os.path.join(HERE, 'polybert_ad_candidates.csv'))
thr = json.load(open(os.path.join(HERE, 'polybert_ad_summary.json')))['thr95_knn5']
def cat(r):
    if r.study == 'uniform': return '기존 60개\n(TT 계열)' if r.group.startswith('TT') else '기존 60개\n(LT 계열)'
    if r.study == 'P4': return {'TT': '같은 예산\n높은 목표값', 'LT': '같은 예산\n낮은 목표값', 'unconditional': '같은 예산\n목표값 없음', 'library': '같은 예산\n기존 모음'}[r.group]
    return '목표값 단계\n(20개)'
AD['cat'] = AD.apply(cat, axis=1)
order = ['기존 60개\n(TT 계열)', '기존 60개\n(LT 계열)', '같은 예산\n높은 목표값', '같은 예산\n낮은 목표값', '같은 예산\n목표값 없음', '같은 예산\n기존 모음', '목표값 단계\n(20개)']
fig, ax = plt.subplots(figsize=(5.6, 3.3))
for i, c in enumerate(order):
    v = AD[AD.cat == c].d_emb.values
    ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=22, color=C[0], edgecolor='white', linewidth=0.6, zorder=3)
    ax.hlines(np.median(v), i - 0.27, i + 0.27, color='#0b0b0b', lw=2, zorder=4)
ax.axhspan(0, thr, color='#e8eef6', zorder=1)
ax.axhline(thr, color=INK2, ls=':', lw=1)
ax.text(-0.4, 1.5, '음영: 학습 구조의 95%가 들어가는 범위', ha='left', va='bottom', fontsize=7.5, color=INK2)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=7.5)
ax.set_ylabel('PolyBERT 공간에서 학습 구조까지의 거리')
ax.set_ylim(0, 58)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_ad.png'), dpi=200); plt.close(fig)

# generator samples (TransCVAE vs minGPT) vs training structures, PolyBERT space
G = pd.read_csv(os.path.join(HERE, 'generator_ood_samples.csv'))
from sklearn.preprocessing import StandardScaler as _SS
from sklearn.neighbors import NearestNeighbors as _NN
_pkg = sys.argv[2] if len(sys.argv) > 2 else None
dist_sets = []
if _pkg:
    _tr = pd.read_csv(os.path.join(_pkg, 'inputs', 'surrogate_training.csv')); _X = np.load(os.path.join(_pkg, 'inputs', 'surrogate_embeddings.npy')).astype(float)
    _Xs = _SS().fit_transform(_X); _dtr = np.zeros(len(_X))
    for f in sorted(_tr.fold.unique()):
        te = _tr.fold.values == f
        _dtr[te] = _NN(n_neighbors=5).fit(_Xs[~te]).kneighbors(_Xs[te])[0].mean(axis=1)
    dist_sets.append(('학습 구조\n(6,270개)', _dtr))
for key, lab in [('TransCVAE (SELFIES-PSMILES) low', 'TransCVAE\n낮은 조건'), ('TransCVAE (SELFIES-PSMILES) high', 'TransCVAE\n높은 조건'),
                 ('minGPT low', 'minGPT\n낮은 조건'), ('minGPT high', 'minGPT\n높은 조건')]:
    dist_sets.append((lab, G[G.set == key].d_emb.values))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
bp = ax.boxplot([v for _, v in dist_sets], widths=0.5, showfliers=False, patch_artist=True,
                medianprops=dict(color='#0b0b0b', lw=2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2), boxprops=dict(edgecolor=INK2))
cols = ['#b9b8b2', C[0], C[0], C[1], C[1]]
for patch, c in zip(bp['boxes'], cols): patch.set_facecolor(c); patch.set_alpha(0.85)
ax.axhline(thr, color=INK2, ls=':', lw=1)
ax.text(1.3, thr + 0.5, '학습 구조의 95%', ha='left', va='bottom', fontsize=7.5, color=INK2)
ax.set_xticks(range(1, len(dist_sets) + 1)); ax.set_xticklabels([l for l, _ in dist_sets], fontsize=7.5)
ax.set_ylabel('PolyBERT 공간에서 학습 구조까지의 거리'); ax.set_ylim(0, 50)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_gen_ood.png'), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.0, 3.6))
hm = (AD.freeLi < 0.7) & (AD.cNE0 > 5e-4)
for st, lab, col, mk in [('uniform', '기존 후보 60개', C[0], 'o'), ('P4', '같은 예산 비교 24개', C[1], 's'), ('P5', '목표값 단계 20개', C[2], '^')]:
    d = AD[(AD.study == st) & ~hm]
    ax.scatter(d.pred_log, d.l_cNE0, s=22, marker=mk, color=col, edgecolor='white', linewidth=0.6, label=lab, zorder=3)
d = AD[hm]
ax.scatter(d.pred_log, d.l_cNE0, s=46, marker='o', facecolor='none', edgecolor='#0b0b0b', linewidth=1.2, label='빨리 움직이는 짧은 구조 (7개)', zorder=4)
lim = [-6.0, -2.2]
ax.plot(lim, lim, ls='--', color=INK2, lw=1, zorder=2)
ax.set_xlim(-6.3, -2.4); ax.set_ylim(lim)
ax.set_xlabel('예측 모델의 전도도 (log$_{10}$ S/cm)'); ax.set_ylabel('MD 전도도 (log$_{10}$ S/cm)')
ax.legend(frameon=False, loc='upper left', fontsize=7.2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_pred_md.png'), dpi=200); plt.close(fig)
print(os.listdir(OUT))
