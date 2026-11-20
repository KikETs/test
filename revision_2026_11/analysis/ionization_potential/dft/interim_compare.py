"""Interim/final comparison of wB97X/def2-SVP vertical IP with GFN2-xTB IP (ok rows only)."""
import csv, sys
from scipy.stats import pearsonr, spearmanr
path = sys.argv[1] if len(sys.argv) > 1 else 'ip50_results.csv'
rows = list(csv.DictReader(open(path)))
ok = [x for x in rows if x['status'] == 'ok']
print(f"{len(rows)} rows, {len(ok)} ok, {len(rows) - len(ok)} not ok:",
      [x['slot_id'] for x in rows if x['status'] != 'ok'])
d = [float(x['IP_dft_eV']) for x in ok]; t = [float(x['IP_xtb_eV']) for x in ok]
print("IP_dft vs IP_xtb: pearson %.3f spearman %.3f" % (pearsonr(d, t)[0], spearmanr(d, t)[0]))
off = [a - b for a, b in zip(d, t)]; m = sum(off) / len(off)
print("offset dft-xtb mean %.2f eV, sd %.2f, range %.2f..%.2f" % (m, (sum((o - m) ** 2 for o in off) / (len(off) - 1)) ** .5, min(off), max(off)))
reps = [x for x in ok if x['rep'] == 'True']
peo = next(x for x in reps if x['slot_id'] == 'PEO_01')
dp = [float(x['IP_dft_eV']) - float(peo['IP_dft_eV']) for x in reps]
tp = [float(x['IP_xtb_eV']) - float(peo['IP_xtb_eV']) for x in reps]
print("representatives (n=%d) dIP vs PEO spearman %.3f" % (len(reps), spearmanr(dp, tp)[0]))
for x, a, b in sorted(zip(reps, dp, tp), key=lambda z: z[1]):
    print("  %-18s dft %+.2f  xtb %+.2f" % (x['slot_id'], a, b))
by = {}
for x, a, b in zip(ok, d, t):
    by.setdefault(x['bond_class'], []).append((a, b))
for k, v in sorted(by.items()):
    print("  %-22s n=%2d  mean IP dft %.2f  xtb %.2f" % (k, len(v), sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)))
