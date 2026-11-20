"""Build unified replica-level table across P4, uniform(legacy 60), P5, PEO."""
import pandas as pd, numpy as np, os, json
R = r"Y:\김영규\동역학 결과"
OUT = os.path.dirname(os.path.abspath(__file__))
P4 = R + r"\iScience_P4_priority_20261021\postprocessing_20261107"
NP = R + r"\non_P4_postprocessing_20261109"

# ---- cNE0/NE replica table
p4r = pd.read_csv(P4 + r"\replica_results.csv"); p4r['study'] = 'P4'
p4r['trajectory_id'] = np.nan; p4r['target_S_cm'] = np.nan
nr = pd.read_csv(NP + r"\replica_results.csv"); nr['arm'] = np.nan
rep = pd.concat([p4r, nr], ignore_index=True)
rep['slot_id'] = rep['slot_id'].astype(str)

# ---- transport fits (collective etc.)
tf_n = pd.read_csv(NP + r"\transport_fits_all.csv")
rows = []
for slot in sorted(os.listdir(P4 + r"\results")):
    for pk in sorted(os.listdir(os.path.join(P4, 'results', slot))):
        f = os.path.join(P4, 'results', slot, pk, 'transport_fits.csv')
        if os.path.exists(f):
            d = pd.read_csv(f); d['study'] = 'P4'; d['slot_id'] = slot; d['packing'] = int(pk.split('_')[1]); rows.append(d)
tf_4 = pd.concat(rows, ignore_index=True)
tf = pd.concat([tf_4, tf_n], ignore_index=True)
tf['slot_id'] = tf['slot_id'].astype(str)

# ---- RDF cutoffs + thermodynamics summary per trajectory (cheap files)
def rdf_rows(base, study_of):
    out = []
    for root, dirs, files in os.walk(base):
        if 'rdf_cutoff.json' in files:
            parts = root.replace(base, '').strip('\\').split('\\')
            j = json.load(open(os.path.join(root, 'rdf_cutoff.json'), encoding='utf-8'))
            if study_of == 'P4':
                study, slot, pk = 'P4', parts[0], parts[1]
            else:
                study, slot, pk = parts[0], parts[1], parts[2]
            out.append(dict(study=study, slot_id=slot, packing=int(pk.split('_')[1]),
                            rdf_O_min_nm=j['Li_TFSI_O']['first_min_nm'], rdf_O_peak_g=j['Li_TFSI_O']['peak_g']))
        if root.count('\\') - base.count('\\') > 3:
            dirs[:] = []
    return out
rdf = pd.DataFrame(rdf_rows(P4 + r"\results", 'P4') + rdf_rows(NP + r"\results", 'np'))

rep.to_pickle(os.path.join(OUT, 'rep.pkl')); tf.to_pickle(os.path.join(OUT, 'tf.pkl')); rdf.to_pickle(os.path.join(OUT, 'rdf.pkl'))
print(rep.shape, tf.shape, rdf.shape)
print(rep.groupby('study').slot_id.nunique(), tf.groupby('study').slot_id.nunique(), rdf.groupby('study').slot_id.nunique())
