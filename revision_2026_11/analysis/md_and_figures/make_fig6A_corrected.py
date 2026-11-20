"""Item 16: replacement for Figure 6A after the endpoint-reinsertion fix.
Numbers from endpoint_fix/corpus_*/graph_audit.json and eval_* (2026-11-18)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; EF = HERE / 'endpoint_fix'
go = json.loads((EF / 'corpus_orig' / 'graph_audit.json').read_text())['all']
gf = json.loads((EF / 'corpus_fixed' / 'graph_audit.json').read_text())['all']
acc = [json.loads((EF / d / 'metrics.json').read_text())['endpoint_pair_accuracy'] for d in ['eval_fixed', 'eval_fixed_s1', 'eval_fixed_s2']]
N = 20000
TEAL, TEAL_L, GREY, INK = '#1a9988', '#9fd6cf', '#d0d0d0', '#222222'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})

rows = [('Submitted\nprocedure', [(go['graph_identical'], TEAL, 'accepted, graph preserved'),
                                  (go['graph_changed'] + go['rdkit_parse_failed'], TEAL_L, 'accepted, graph changed'),
                                  (N - go['n'], GREY, 'excluded')]),
        ('Corrected\nprocedure', [(gf['graph_identical'], TEAL, None), (0, TEAL_L, None), (N - gf['n'], GREY, None)])]
fig, ax = plt.subplots(figsize=(3.6, 2.1))
for y, (lab, segs) in zip([1, 0], rows):
    left = 0
    for n, col, name in segs:
        if n == 0: continue
        ax.barh(y, n / N * 100, left=left, color=col, edgecolor='white', height=0.55, label=name, hatch='////' if col == TEAL_L else None)
        frac = n / N * 100
        if frac > 6:
            ax.text(left + frac / 2, y, f'{frac:.1f}%', ha='center', va='center', color='white' if col == TEAL else INK,
                    fontsize=7.5 if frac > 20 else 6.5)
        left += frac
ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 100); ax.set_xlabel('Share of 20,000 PI1M structures (%)')
ax.text(99, -0.52, f'held-out endpoint-pair accuracy {min(acc):.3f}–{max(acc):.3f} (n = {gf["n"] - 15979 - 1997:,}, three seeds)',
        ha='right', va='center', fontsize=6, color=INK)
ax.legend(frameon=False, fontsize=6, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.1, columnspacing=0.7, handletextpad=0.4)
ax.set_ylim(-0.8, 1.4)
fig.tight_layout()
out = HERE / 'figures'; out.mkdir(exist_ok=True)
fig.savefig(out / 'fig6A_corrected.png', dpi=300); fig.savefig(out / 'fig6A_corrected.pdf')
print('saved', [round(a, 4) for a in acc], go, gf)
