"""Revised Figure 6: top row (A, B) redrawn, bottom row (C, D) and legend kept from the submitted figure.
A: corrected endpoint audit only (the letters show the submitted panel separately).
B: ANU count under top-tail conditioning, same models, labels, and colors as the submitted panel, drawn so that
   bars start at the axis (the submitted panel let bars run under the category labels).
Data: endpoint_fix/* (A); MODELS/FCD_runs/final_summary_all_models_repeated.csv and manuscript Table 1 (minGPT) (B).
usage: make_figure6_revised.py <submitted image6.tiff>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'mathtext.default': 'regular'})
EF = HERE / 'endpoint_fix'
gf = json.loads((EF / 'corpus_fixed' / 'graph_audit.json').read_text())['all']
acc = [json.loads((EF / d / 'metrics.json').read_text())['endpoint_pair_accuracy'] for d in ['eval_fixed', 'eval_fixed_s1', 'eval_fixed_s2']]
N = 20000; kept = gf['graph_identical'] / N * 100

S = pd.read_csv(r'D:\고분자논문\f9\MY_PAPER_RELATED\MODELS\FCD_runs\final_summary_all_models_repeated.csv')
hi = S[S.cond_criterion == 'condz_high'].set_index('model_key').all_novel_unique_mean
bars = [('PSMILES TransCVAE', hi['TransCVAE_PSMILES'], '#1f5fd0'),
        ('minGPT', 10846.0, '#7f7f7f'),                                    # manuscript Table 1 (archived comparator)
        ('SELFIES-PSMILES TransCVAE', hi['TransCVAE'], '#008b8b'),
        ('Causal Transformer (SELFIES-PSMILES)', hi['Encoder_Only'], '#2ca02c'),
        ('PSMILES Encoder-only', hi['Encoder_Only_PSMILES'], '#9467bd'),
        ('PSMILES LSTM-CVAE', hi['LSTM_CVAE_PSMILES'], '#ff7f0e'),
        ('SELFIES LSTM-CVAE', hi['LSTM_CVAE'], '#d62728')]

fig = plt.figure(figsize=(6.2, 2.4))
# ---- A
ax = fig.add_axes([0.05, 0.50, 0.24, 0.20]); ax.axis('off')
ax.barh(0, kept, color='#008b8b', edgecolor='black', lw=0.8, height=0.8)
ax.barh(0, 100 - kept, left=kept, color='#cccccc', edgecolor='black', lw=0.8, height=0.8)
ax.text(kept / 2, 0, f'{kept:.1f}%', ha='center', va='center', color='white', fontsize=11, fontweight='bold')
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 0.5)
fig.text(0.05, 0.44, 'Accepted with the input graph preserved\n(of 20,000 PI1M structures)', ha='left', va='top', fontsize=7.5)
fig.text(0.05, 0.26, f'Test endpoint-pair accuracy\n{min(acc):.3f}–{max(acc):.3f} (n = 1,978; 3 seeds)', ha='left', va='top', fontsize=7.5)
fig.text(0.015, 0.86, 'A', fontsize=13, fontweight='bold')
# ---- B
ax = fig.add_axes([0.66, 0.30, 0.31, 0.58])
y = np.arange(len(bars))[::-1]
ax.barh(y, [b[1] for b in bars], left=0, color=[b[2] for b in bars], edgecolor='black', lw=0.6, height=0.5)
ax.set_xscale('log'); ax.set_xlim(5, 8e4)
ax.set_yticks(y); ax.set_yticklabels([b[0] for b in bars], fontsize=7.8)
ax.set_xlabel('ANU count (of 51,200), top-tail target', fontsize=9.5)
fig.text(0.33, 0.86, 'B', fontsize=13, fontweight='bold')
fig.savefig(OUT / 'fig6_toprow.png', dpi=600); plt.close(fig)

old = Image.open(sys.argv[1]).convert('RGB')                     # 3720 x 3480 at 600 dpi
top = Image.open(OUT / 'fig6_toprow.png').convert('RGB')         # 3720 x 1440
assert top.size[0] == old.size[0], (top.size, old.size)
old.paste(Image.new('RGB', (old.width, 1450), 'white'), (0, 0))
old.paste(top, (0, 0))
old.save(OUT / 'Figure6_revised.png', dpi=(600, 600)); old.save(OUT / 'Figure6_revised.tif', dpi=(600, 600), compression='tiff_lzw')
print({b[0]: b[1] for b in bars}, round(kept, 2), [round(a, 3) for a in acc])
