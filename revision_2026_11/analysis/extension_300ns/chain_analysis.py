#!/usr/bin/env python3
"""Li-chain residence and polymer dynamics on the 100 ns -> end extension segment (5 ps stride).

Per job (jobs/<id>/extend.part0002.xtc, topology from extend.part0002.gro):
  * polymer = all non-LI/TFSI residues (one residue per chain); coordinating atoms = polymer atoms named O* or N*;
  * Li-polymer heteroatom RDF (every 50 ps) -> first minimum = coordination cutoff;
  * every 5 ps: incremental minimum-image unwrapping of Li, all polymer atoms (-> chain COM) and coordinating atoms;
    Li-chain contact matrix (Li within cutoff of >= 1 heteroatom of that chain);
  * MSD (all time origins) of Li, chain COM, polymer heteroatoms (segment proxy);
  * intermittent Li-chain residence correlation C(t) = <h(0)h(t)>/<h>, continuous contact episodes,
    number of chains per Li, chain-contact changes per Li;
  * Rg / end-to-end distance from the final frame made whole by gmx trjconv -pbc mol.
usage: chain_analysis.py <job_id>
"""
import os, sys, json, subprocess, datetime as dt
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[k] = '1'
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'pp'))
from numerics import fft_msd, first_peak_minimum
from scipy.fft import rfft, irfft, next_fast_len
STRIDE, DT = 10, 0.5  # 5 ps
GMX = '/usr/local/gromacs/bin/gmx'

def now(): return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def chunk_msd(c):
    out = np.zeros(len(c)); m = c.shape[1]
    for s in range(0, m, 20):
        sub = np.asarray(c[:, s:s + 20], dtype=np.float64); out += fft_msd(sub) * sub.shape[1] / m
    return out
def autocorr_sum(x):  # x: (T, n) 0/1 -> sum over series of <x(t)x(t+k)> with all origins
    T = len(x); nfft = next_fast_len(2 * T); acc = np.zeros(T)
    for s in range(0, x.shape[1], 200):
        f = rfft(x[:, s:s + 200].astype(np.float64), n=nfft, axis=0)
        acc += irfft(f * f.conj(), n=nfft, axis=0)[:T].sum(axis=1)
    return acc / (T - np.arange(T))

def main(jid):
    import MDAnalysis as mda
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from MDAnalysis.lib.distances import capped_distance
    job = BASE / 'jobs' / jid; out = job / 'chain_analysis'; out.mkdir(exist_ok=True)
    u = mda.Universe(str(job / 'extend.part0002.gro'))
    li = u.select_atoms('resname LI'); poly = u.select_atoms('not resname LI TFSI')
    het = poly.select_atoms('name O* N*')
    if len(het) == 0:  # e.g. a pure hydrocarbon backbone: no Li-chain coordination to follow
        (out / 'summary.json').write_text(json.dumps({'job': jid, 'skipped': 'no O/N atoms in polymer', 'finished': now()}) + '\n'); return
    chains = poly.residues; nch = len(chains)
    chain_of_atom = np.searchsorted(chains.resindices, poly.resindices)
    het_chain = np.searchsorted(chains.resindices, het.resindices)
    pidx, hidx = poly.indices, het.indices
    # masses by element initial (C, H, O, N, S, F, ...)
    mtab = {'C': 12.011, 'H': 1.008, 'O': 15.999, 'N': 14.007, 'S': 32.06, 'F': 18.998, 'P': 30.974, 'B': 10.81, 'Si': 28.085}
    pm = np.array([mtab.get(n[:2] if n[:2] in mtab else n[0], 12.0) for n in poly.names])
    W = np.zeros((nch, len(pidx)));
    for c in range(nch):
        sel = chain_of_atom == c; W[c, sel] = pm[sel] / pm[sel].sum()
    info = {'job': jid, 'chains': nch, 'atoms_per_chain': float(len(pidx) / nch), 'heteroatoms_per_chain': float(len(hidx) / nch),
            'heteroatom_names': sorted(set(het.names))}
    # pass 1: RDF Li-het for cutoff (every 50 ps, first 100k frames is enough)
    edges = np.arange(0, 1.0 + 1e-9, 0.002); cnt = np.zeros(len(edges) - 1); nr = 0
    with XTCFile(str(job / 'extend.part0002.xtc'), 'r') as tr:
        for i, fr in enumerate(tr):
            if i > 400000: break
            if i % 100: continue
            L = np.diag(fr.box).astype(float); V = float(np.prod(L))
            _, d = capped_distance(fr.x[li.indices] * 10, fr.x[hidx] * 10, 10.0, box=np.r_[L * 10, [90, 90, 90]].astype(np.float32), return_distances=True)
            cnt += np.histogram(d / 10, bins=edges)[0]; nr += 1
    r = (edges[:-1] + edges[1:]) / 2; g = cnt / (nr * len(li) * len(hidx) * 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3) / V)
    np.savetxt(out / 'rdf_Li_polymer_het.xvg', np.c_[r, g], fmt='%.6g')
    rs = first_peak_minimum(r, g); cut = rs['first_min_nm']; info['rdf'] = rs
    # pass 2: unwrap + contacts every 5 ps
    with XTCFile(str(job / 'extend.part0002.xtc'), 'r') as tr: nfr = len(tr)
    T = (nfr - 1) // STRIDE + 1
    LI = np.zeros((T, len(li), 3), np.float32); COM = np.zeros((T, nch, 3)); HET = np.zeros((T, len(hidx), 3), np.float32)
    H = np.zeros((T, len(li), nch), np.uint8); nO = np.zeros((T, len(li)), np.uint8)
    k = 0; prev = None
    with XTCFile(str(job / 'extend.part0002.xtc'), 'r') as tr:
        for i, fr in enumerate(tr):
            if i % STRIDE: continue
            L = np.diag(fr.box).astype(float); x = fr.x.astype(float)
            cur = np.concatenate([x[li.indices], x[pidx]])
            if prev is None: un = cur.copy()
            else:
                d = cur - prev; d -= L * np.rint(d / L); assert np.max(abs(d / L)) < .45; un += d
            prev = cur
            LI[k] = un[:len(li)]; pu = un[len(li):]; COM[k] = W @ pu
            HET[k] = pu[np.searchsorted(pidx, hidx)]
            pr = capped_distance(x[li.indices] * 10, x[hidx] * 10, cut * 10, box=np.r_[L * 10, [90, 90, 90]].astype(np.float32), return_distances=False)
            if len(pr):
                np.add.at(nO[k], pr[:, 0], 1); np.add.at(H[k], (pr[:, 0], het_chain[pr[:, 1]]), 1)
            k += 1
            if k % 5000 == 0: (out / 'progress.txt').write_text(f'{now()} {k}/{T}\n')
    assert k == T
    t = np.arange(T) * STRIDE * DT / 1000  # ns
    msd = {'Li': chunk_msd(LI), 'chain_COM': chunk_msd(COM), 'polymer_heteroatom': chunk_msd(HET)}
    np.savez_compressed(out / 'msd.npz', lag_ns=t, **msd)
    # residence: 'bound' = chain gives >= 2 heteroatoms within cutoff (same rule as the Li-TFSI association); >= 1 kept as a check
    np.savez_compressed(out / 'coordination_counts.npz', per_Li_total=nO, per_Li_chain_mean=H.mean(axis=0))
    Hc = H; res = {}
    for rule, mn in [('ge1', 1), ('ge2', 2)]:
        hh = (Hc >= mn).astype(np.uint8).reshape(T, -1)
        res[rule] = autocorr_sum(hh) / hh.sum(axis=1).mean()
    np.savez_compressed(out / 'residence.npz', lag_ns=t, **{'C_' + k: v for k, v in res.items()})
    C = res['ge2']; H = (Hc >= 2).astype(np.uint8); hs = H.reshape(T, -1); occ = hs.mean()
    info['C_ge1_at_ns'] = {str(x): float(res['ge1'][np.argmin(abs(t - x))]) for x in [1, 10, 50, 100, 200]}
    info['heteroatoms_within_cutoff_per_Li_mean'] = float(nO.mean())
    nch_per_li = H.sum(axis=2)
    frac = {str(n): float((nch_per_li == n).mean()) for n in range(4)}
    # continuous episodes (5 ps resolution), Li-chain pairs
    ep = []; cens = 0
    for j in range(hs.shape[1]):
        s = hs[:, j]
        if not s.any(): continue
        dif = np.diff(np.r_[0, s, 0].astype(int)); st = np.flatnonzero(dif == 1); en = np.flatnonzero(dif == -1)
        for a, b in zip(st, en):
            if a == 0 or b == T: cens += 1
            else: ep.append((b - a) * STRIDE * DT / 1000)
    ep = np.array(ep)
    gained = (np.diff(H.astype(np.int8), axis=0) == 1).sum() / len(li) / (t[-1] / 100)
    # Li per-chain whole-run: distinct chains visited
    visited = (H.sum(axis=0) > 0).sum(axis=1)
    def ttl(curve, lev):
        i = np.flatnonzero(curve < lev); return float(t[i[0]]) if len(i) else None
    # Rg / end-to-end from whole final frame
    subprocess.run(f'echo 0 | {GMX} trjconv -s {job}/extend.tpr -f {job}/extend.part0002.gro -o {out}/whole.gro -pbc mol', shell=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    w = mda.Universe(str(out / 'whole.gro')); wp = w.select_atoms('not resname LI TFSI')
    rg = [float(res.atoms.radius_of_gyration()) for res in wp.residues]
    heavy = [res.atoms.select_atoms('not name H*') for res in wp.residues]
    ree = [float(np.linalg.norm(h.positions[-1] - h.positions[0]) / 10) for h in heavy]
    info.update({'cutoff_nm': cut, 'frames_5ps': T, 'segment_ns': float(t[-1]),
                 'contact_occupancy': float(occ), 'chains_per_Li_fraction': frac,
                 'Li_with_no_chain_fraction': frac['0'],
                 'C_intermittent_at_ns': {str(x): float(C[np.argmin(abs(t - x))]) for x in [1, 10, 50, 100, 200]},
                 'C_intermittent_1_over_e_ns': ttl(C, np.exp(-1)), 'C_intermittent_half_ns': ttl(C, 0.5),
                 'episodes_closed': int(len(ep)), 'episodes_censored': int(cens),
                 'episode_mean_ns': float(ep.mean()) if len(ep) else None,
                 'episode_time_weighted_mean_ns': float((ep**2).sum() / ep.sum()) if len(ep) else None,
                 'new_chain_contacts_per_Li_per_100ns': float(gained),
                 'distinct_chains_visited_per_Li_median': float(np.median(visited)), 'distinct_chains_visited_per_Li_max': int(visited.max()),
                 'Rg_nm_mean': float(np.mean(rg) / 10), 'Rg_nm_sd': float(np.std(rg) / 10), 'Ree_heavy_first_last_nm_mean': float(np.mean(ree)),
                 'MSD_nm2': {sp: {str(x): float(v[np.argmin(abs(t - x))]) for x in [1, 10, 50, 100, 200]} for sp, v in msd.items()},
                 'finished': now()})
    (out / 'summary.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n')

if __name__ == '__main__': main(sys.argv[1])
