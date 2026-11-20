#!/usr/bin/env python3
"""Long-trajectory analysis for the extension runs (100 ns -> 300/500 ns).

Same estimators as the frozen non-P4/P4 postprocessing engine (engine.py / numerics.py):
  * Li atom, TFSI N marker and TFSI mass COM, incremental minimum-image unwrapping at every 0.5 ps frame;
  * baseline association = Li-TFSI O RDF first minimum (taken from the 0-100 ns analysis), >= 2 O contacts, every 1 ps;
  * all-time-origin FFT MSD, linear fits on fixed lag windows, cNE0 with formal cluster charge, NE, collective.
0-100 ns is not re-read: the stored 0-100 ns unwrapped ion coordinates and cluster populations are continued.
The 100 ns boundary is checked against the extension's first frame when it duplicates t = 100000 ps.

usage: ext_analysis.py <job_id> <prior_results_dir>
"""
import os, sys, json, datetime as dt
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[k] = '1'
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'pp'))
from numerics import fit, fft_msd, add_pop, sigma_from_pop, first_peak_minimum

T_K, DT, ADT = 353.0, 0.5, 1.0
E, KB = 1.602176634e-19, 1.380649e-23

def now(): return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def write(p, obj):
    t = Path(str(p) + '.tmp'); t.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n'); t.replace(p)

def topology(gro):
    import MDAnalysis as mda, collections
    u = mda.Universe(str(gro))
    li, n, o = [u.select_atoms(s) for s in ['resname LI', 'resname TFSI and name N*', 'resname TFSI and name O*']]
    assert (len(li), len(n), len(o)) == (100, 100, 400)
    amap = {int(r): i for i, r in enumerate(n.resindices)}
    oxmap = np.array([amap[int(r)] for r in o.resindices])
    atomidx = np.array([r.atoms.indices for r in n.residues]); assert atomidx.shape == (100, 15)
    masses = {'C': 12.011, 'F': 18.998403163, 'N': 14.007, 'O': 15.999, 'S': 32.06}
    el = [[a.name[0] for a in r.atoms] for r in n.residues]
    assert all(dict(collections.Counter(e)) == {'C': 2, 'F': 6, 'N': 1, 'O': 4, 'S': 2} for e in el)
    w = np.array([[masses[e] for e in ee] for ee in el]); w /= w.sum(axis=1)[:, None]
    return li, n, o, oxmap, atomidx, w

def chunk_msd(c):
    out = np.zeros(len(c)); m = c.shape[1]
    for s in range(0, m, 10):
        sub = np.asarray(c[:, s:s + 10], dtype=np.float64); out += fft_msd(sub) * sub.shape[1] / m
    return out

def main(jid, prior):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from MDAnalysis.lib.distances import capped_distance
    job = BASE / 'jobs' / jid; prior = Path(prior); out = job / 'analysis_long'; out.mkdir(exist_ok=True)
    prog = lambda **kw: write(out / 'progress.json', {**kw, 'updated': now(), 'pid': os.getpid()})
    xtc, gro = job / 'extend.part0002.xtc', job / 'extend.part0002.gro'
    assert gro.exists(), 'run not finished (no final gro)'
    li, an, ox, oxmap, atomidx, mass = topology(gro)
    cut = json.loads((prior / 'rdf_cutoff.json').read_text())['Li_TFSI_O']['first_min_nm']
    old = np.load(prior / 'ion_coordinates_nm.npy', mmap_mode='r'); n0 = old.shape[0]
    assert old.shape[1:] == (300, 3) and n0 == 200001
    pz = np.load(prior / 'cluster_populations.npz', allow_pickle=True)
    assert str(pz['names'][0]) == 'baseline_O2_RDFmin'; pop_prior = pz['populations'][0]  # per-frame average, 100001 frames

    # pass 1: count frames and read box
    with XTCFile(str(xtc), 'r') as tr:
        nfr = len(tr); f0 = tr.read(); t_first = float(f0.time)
    dup = abs(t_first - 100000.0) < 1e-3
    assert dup or abs(t_first - 100000.5) < 1e-3, t_first
    nf_ext = nfr - (1 if dup else 0); nf = n0 + nf_ext
    end_ps = (nf - 1) * DT; total_ns = end_ps / 1000
    if (out / 'read_pass.npz').exists():  # resume after the expensive read pass
        rp = np.load(out / 'read_pass.npz', allow_pickle=True)
        pops = rp['pops'].item(); kcount = rp['kcount'].item(); rdfc, rdf_frames = rp['rdfc'], int(rp['rdf_frames'])
        box0, max_step, boundary_err = rp['box0'], float(rp['max_step']), rp['boundary_err'].item()
        edges = np.arange(0, 1.0 + 1e-9, 0.002)
        coord = np.load(out / 'ion_coordinates_nm.npy', mmap_mode='r'); assert coord.shape[0] == nf
        return post(jid, prior, out, prog, coord, nf, total_ns, cut, pops, kcount, rdfc, rdf_frames, edges, box0, max_step, boundary_err, dup)
    coord = np.lib.format.open_memmap(out / 'ion_coordinates_nm.npy', mode='w+', dtype='float32', shape=(nf, 300, 3))
    for s in range(0, n0, 20000): coord[s:s + 20000] = old[s:s + 20000]
    prev = np.asarray(old[-1], dtype=float); un = prev.copy()
    box0 = None; max_step = 0.; boundary_err = None
    pops = {b: np.zeros((101, 101)) for b in range(int(round(total_ns / 100)))}; kcount = {b: 0 for b in pops}
    pops[0] = pop_prior * 100001; kcount[0] = 100001
    edges = np.arange(0, 1.0 + 1e-9, 0.002); rdfc = np.zeros(len(edges) - 1); rdf_frames = 0
    n = n0
    with XTCFile(str(xtc), 'r') as tr:
        for i, fr in enumerate(tr):
            t = float(fr.time); L = np.diag(np.asarray(fr.box, dtype=float))
            if box0 is None: box0 = L.copy()
            assert np.allclose(L, box0, atol=1e-6)
            x = fr.x
            anchor = x[an.indices].astype(float)
            internal = x[atomidx].astype(float) - anchor[:, None, :]; internal -= L * np.rint(internal / L)
            cur = np.concatenate([x[li.indices], anchor, anchor + (internal * mass[:, :, None]).sum(axis=1)])
            d = cur - prev; d -= L * np.rint(d / L)
            if i == 0 and dup:
                boundary_err = float(np.max(abs(d))); assert boundary_err <= 0.0031, boundary_err
                prev = un + d; continue  # same frame as stored t=100 ns
            assert abs(t - n * DT) < 1e-3, (t, n)
            max_step = max(max_step, float(np.max(abs(d / L)))); un = un + d; prev = cur
            # keep prev as wrapped current (difference is min-imaged anyway)
            coord[n] = un
            if abs(t - round(t)) < 1e-5:
                b = min(int(t // 100000), len(pops) - 1)
                pairs, dist = capped_distance(x[li.indices] * 10, x[ox.indices] * 10, cut * 10,
                                              box=np.r_[L * 10, [90., 90., 90.]].astype(np.float32), return_distances=True)
                codes = pairs[:, 0] * 100 + oxmap[pairs[:, 1]] if len(pairs) else np.empty(0, np.int64)
                ids, cnt = np.unique(codes, return_counts=True)
                add_pop(pops[b], ids[cnt >= 2].astype(np.int64)); kcount[b] += 1
                if int(round(t)) % 20 == 0:
                    pr, ds = capped_distance(x[li.indices] * 10, x[ox.indices] * 10, 10.0,
                                             box=np.r_[L * 10, [90., 90., 90.]].astype(np.float32), return_distances=True)
                    rdfc += np.histogram(ds / 10, bins=edges)[0]; rdf_frames += 1
            n += 1
            if n % 20000 == 0: coord.flush(); prog(stage='read_extension', ns=t / 1000, of_ns=total_ns)
    assert n == nf and max_step < .45
    coord.flush()
    np.savez(out / 'read_pass.npz', pops=np.array(pops, dtype=object), kcount=np.array(kcount, dtype=object), rdfc=rdfc,
             rdf_frames=rdf_frames, box0=box0, max_step=max_step, boundary_err=np.array(boundary_err, dtype=object))
    return post(jid, prior, out, prog, coord, nf, total_ns, cut, pops, kcount, rdfc, rdf_frames, edges, box0, max_step, boundary_err, dup)

def post(jid, prior, out, prog, coord, nf, total_ns, cut, pops, kcount, rdfc, rdf_frames, edges, box0, max_step, boundary_err, dup):
    # RDF check on the extension part (every 20 ps)
    r = (edges[:-1] + edges[1:]) / 2; V = float(np.prod(box0)); shell = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3)
    g = rdfc / (rdf_frames * 100 * 400 * shell / V)
    np.savetxt(out / 'rdf_extension.xvg', np.c_[r, g], fmt='%.8g')
    rdf_ext = first_peak_minimum(r, g)

    prog(stage='MSD')
    t = np.arange(nf) * DT / 1000
    curves = {nm: chunk_msd(coord[:, s:s + 100]) for nm, s in [('Li', 0), ('TFSI_N', 100), ('TFSI_COM', 200)]}
    a = np.asarray(coord[:, :100], dtype=float).sum(axis=1); bq = np.asarray(coord[:, 200:], dtype=float).sum(axis=1)
    curves['collective'] = fft_msd((a - bq)[:, None, :])
    conv = E**2 * 1e16 / (6 * KB * T_K * V)
    wins = [(lo, hi) for lo, hi in [(5, 20), (10, 25), (10, 50), (20, 100), (50, 150), (100, 250)] if hi <= total_ns / 2 + 1e-9]
    fits = []
    for lo, hi in wins:
        for nm, c in curves.items():
            f = fit(t, c, lo, hi); f.update(species=nm, method=f'fixed_{lo}_{hi}ns', kind='full', trajectory_ns=total_ns)
            if nm == 'collective': f['sigma_signed_S_cm'] = f['slope_nm2_per_ns'] * conv; f.pop('D_cm2s', None)
            fits.append(f)
    # independent 100 ns blocks and prefixes
    blocks = [('block', s, 100) for s in range(0, int(total_ns), 100)] + [('prefix', 0, p) for p in range(100, int(total_ns) + 1, 100)]
    for kind, s, ln in blocks:
        lo = int(round(s * 1000 / DT)); hi = int(round((s + ln) * 1000 / DT)) + 1
        for nm, st in [('Li', 0), ('TFSI_N', 100), ('TFSI_COM', 200)]:
            c = chunk_msd(coord[lo:hi, st:st + 100])
            for wlo, whi in [(5, 20), (10, 50)]:
                f = fit(t[:len(c)], c, wlo, whi)
                fits.append(dict(f, species=nm, method=f'fixed_{wlo}_{whi}ns', kind=kind, segment_start_ns=s, trajectory_ns=ln))
        prog(stage='blocks', kind=kind, start=s, length=ln)
    F = pd.DataFrame(fits); F.to_csv(out / 'transport_fits.csv', index=False)
    np.savez_compressed(out / 'MSD_curves.npz', lag_ns=t[::20], **{k: v[::20] for k, v in curves.items()})

    # cNE0 / NE
    names = sorted(pops); ptot = sum(pops[b] for b in names) / sum(kcount[b] for b in names)
    pref = E**2 / (KB * T_K * V * 1e-21)
    def D(kind, sp, method, s=None):
        q = F[(F.kind == kind) & (F.species == sp) & (F.method == method)]
        if s is not None: q = q[q.segment_start_ns == s]
        return float(q.D_cm2s.iloc[0])
    sig = []
    for lo, hi in wins:
        m = f'fixed_{lo}_{hi}ns'; dl, dn = D('full', 'Li', m), D('full', 'TFSI_N', m)
        sc = float(F[(F.kind == 'full') & (F.species == 'collective') & (F.method == m)].sigma_signed_S_cm.iloc[0])
        sig.append({'scope': 'full_0_%g' % total_ns, 'method': m, 'sigma_cNE0_S_cm': sigma_from_pop(ptot, dl, dn, V, T_K, 101),
                    'sigma_NE_S_cm': pref * 100 * (dl + dn), 'sigma_collective_S_cm': sc, 'D_Li_cm2s': dl, 'D_TFSI_N_cm2s': dn,
                    'free_Li_fraction': ptot[1, 0] / 100, 'free_TFSI_fraction': ptot[0, 1] / 100})
    for b in names:
        pb = pops[b] / kcount[b]
        for m in ['fixed_5_20ns', 'fixed_10_50ns']:
            dl, dn = D('block', 'Li', m, b * 100), D('block', 'TFSI_N', m, b * 100)
            sig.append({'scope': f'block_{b*100}_{b*100+100}ns', 'method': m, 'sigma_cNE0_S_cm': sigma_from_pop(pb, dl, dn, V, T_K, 101),
                        'sigma_NE_S_cm': pref * 100 * (dl + dn), 'D_Li_cm2s': dl, 'D_TFSI_N_cm2s': dn,
                        'free_Li_fraction': pb[1, 0] / 100, 'free_TFSI_fraction': pb[0, 1] / 100})
    pd.DataFrame(sig).to_csv(out / 'conductivity.csv', index=False)
    np.savez_compressed(out / 'block_populations.npz', **{f'block_{b}': pops[b] / kcount[b] for b in names})
    write(out / 'summary.json', {'job': jid, 'prior': str(prior), 'trajectory_ns': total_ns, 'frames': nf, 'V_nm3': V,
          'cutoff_nm_from_0_100ns': cut, 'rdf_extension_first_min_nm': rdf_ext['first_min_nm'], 'rdf_extension': rdf_ext,
          'boundary_duplicate_frame': dup, 'boundary_max_coordinate_difference_nm': boundary_err,
          'max_unwrap_step_fraction': max_step, 'association_frames': kcount, 'windows': wins, 'finished': now()})
    prog(stage='done')

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
