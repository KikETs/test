"""P4-validated estimators, isolated non-P4 source adapters."""
from pathlib import Path
import os, json, datetime as dt, hashlib, collections
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
import pandas as pd
from numerics import fit, fft_msd, add_pop, mark_episodes, persistence_pops, first_peak_minimum, sigma_from_pop, add_pop_from_codes
from sources import open_frames, thermodynamics
BASE=Path(__file__).resolve().parents[1]
C=json.loads((BASE/'protocol.json').read_text(encoding='utf8'))


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def encode(x):
    if isinstance(x, np.generic):
        return x.item()
    return str(x)

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=encode) + '\n', encoding='utf-8')
    tmp.replace(path)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()

def progress(dest, stage, **values):
    write(dest / 'progress.json', {'stage': stage, 'pid': os.getpid(), 'updated_utc': now(), **values})

def topology(gro):
    import MDAnalysis as mda
    u = mda.Universe(str(gro))
    li, n, o = [u.select_atoms(s) for s in ['resname LI', 'resname TFSI and name N*', 'resname TFSI and name O*']]
    assert (len(li), len(n), len(o)) == (100, 100, 400)
    amap = {int(r): i for i, r in enumerate(n.resindices)}
    oxmap = np.array([amap[int(r)] for r in o.resindices])
    atomidx = np.array([r.atoms.indices for r in n.residues])
    assert atomidx.shape == (100, 15)
    masses = {'C': 12.011, 'F': 18.998403163, 'N': 14.007, 'O': 15.999, 'S': 32.06}
    elements = [[a.name[0] for a in r.atoms] for r in n.residues]
    assert all(dict(collections.Counter(e)) == {'C': 2, 'F': 6, 'N': 1, 'O': 4, 'S': 2} for e in elements)
    weights = np.array([[masses[e] for e in ee] for ee in elements])
    weights /= weights.sum(axis=1)[:, None]
    return u, li, n, o, oxmap, atomidx, weights

def rdf(cache, dest, end_ps, o, n):
    if C.get('native_windows'):
        from MDAnalysis.lib.formats.libmdaxdr import XTCFile
        from MDAnalysis.lib.distances import capped_distance
        u, li, an, ox, _, _, _ = topology(cache.gro)
        width, rmax = C['rdf_bin_nm'], C['rdf_rmax_nm']
        radii = np.arange(int(round(rmax / width))) * width
        edges = np.r_[0., radii[1:] - width / 2, radii[-1] + width / 2]
        shell = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3)
        counts = np.zeros((len(radii), 2), dtype=np.int64)
        ids = np.r_[ox.indices, an.indices]
        frames = 0
        with open_frames(cache) as tr:
            for frame in tr:
                if frame.time > end_ps + 1e-5:
                    break
                length = np.diag(frame.box).astype(float)
                if frames == 0:
                    volume = float(np.prod(length))
                assert np.isclose(np.prod(length), volume, rtol=1e-6)
                pairs, distances = capped_distance(frame.x[li.indices] * 10, frame.x[ids] * 10,
                    edges[-1] * 10, box=np.r_[length * 10, [90., 90., 90.]].astype(np.float32),
                    return_distances=True, method='nsgrid')
                for k, mask in enumerate([pairs[:, 1] < len(ox), pairs[:, 1] >= len(ox)]):
                    counts[:, k] += np.histogram(distances[mask] / 10, bins=edges)[0]
                frames += 1
                if frames % 10000 == 0:
                    progress(dest, 'rdf', processed_ns=float(frame.time) / 1000, native_frames=frames)
        assert frames == int(round(end_ps / C['saved_dt_ps'])) + 1
        g = counts / (frames * len(li) * np.array([len(ox), len(an)])[None, :] * shell[:, None] / volume)
        np.savetxt(dest / 'rdf.xvg', np.c_[radii, g], fmt='%.10g')
        np.savetxt(dest / 'coordination.xvg', np.c_[radii, np.cumsum(counts, axis=0) / (frames * len(li))], fmt='%.10g')
        stats = first_peak_minimum(radii, g[:, 0])
        assert np.isfinite(stats['first_min_nm']) and .15 < stats['first_min_nm'] <= .60
        write(dest / 'rdf_cutoff.json', {'Li_TFSI_O': stats, 'Li_TFSI_N': first_peak_minimum(radii, g[:, 1]),
              'method': 'source-preserved smoothing/minimum with native pair-distance RDF histogram',
              'frames': frames, 'native_dt_ps': C['saved_dt_ps'], 'bin_nm': width,
              'normalization': 'pair counts / frames / N_Li / N_selected * volume / spherical shell volume'})
        return stats['first_min_nm']
    selection = 'resname TFSI and name ' + ' '.join(sorted(set(o.names))) + '; resname TFSI and name ' + ' '.join(sorted(set(n.names)))
    cmd = [GMX, 'rdf', '-f', str(cache / 'production.xtc'), '-s', str(cache / 'production.tpr'),
           '-o', str(dest / 'rdf.xvg'), '-cn', str(dest / 'coordination.xvg'), '-ref', 'resname LI',
           '-sel', selection, '-bin', str(C['rdf_bin_nm']), '-rmax', str(C['rdf_rmax_nm']),
           '-dt', str(C['rdf_dt_ps']), '-e', str(end_ps), '-xvg', 'none']
    run(cmd, dest / 'rdf.log')
    a = np.loadtxt(dest / 'rdf.xvg')
    stats = first_peak_minimum(a[:, 0], a[:, 1])
    assert np.isfinite(stats['first_min_nm']) and .15 < stats['first_min_nm'] <= .60
    write(dest / 'rdf_cutoff.json', {'Li_TFSI_O': stats, 'Li_TFSI_N': first_peak_minimum(a[:, 0], a[:, 2]),
                                    'method': 'source-preserved 7-bin smoothing and first minimum rule', 'command': cmd})
    return stats['first_min_nm']

def chunk_msd(coords):
    # Same all-time-origin estimator as the validated P1 function, with lower peak memory.
    count = coords.shape[1]
    result = np.zeros(len(coords))
    for start in range(0, count, 10):
        sub = np.asarray(coords[:, start:start + 10], dtype=np.float64)
        result += fft_msd(sub) * sub.shape[1] / count
    return result

def analyze(cache, dest, end_ps):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from MDAnalysis.lib.distances import capped_distance
    u, li, an, ox, oxmap, atomidx, mass = topology(cache.gro)
    progress(dest, 'rdf', end_ps=end_ps)
    cutoff = rdf(cache, dest, end_ps, ox, an)
    variants = [('baseline_O2_RDFmin', cutoff, 2), ('O1_RDFmin', cutoff, 1),
                ('O2_RDFmin_minus0p02', cutoff - .02, 2), ('O2_RDFmin_plus0p02', cutoff + .02, 2), ('O2_fixed0p28', .28, 2)]
    nf = int(round(end_ps / C['saved_dt_ps'])) + 1
    ns = int(round(end_ps / C['association_dt_ps'])) + 1
    xyzout = np.lib.format.open_memmap(dest / 'ion_coordinates_nm.npy', mode='w+', dtype='float32', shape=(nf, 300, 3))
    contacts = np.zeros((ns, 10000), np.uint8)
    pops = np.zeros((5, 101, 101))
    prefixes, max_step, k = {}, 0., 0
    n = 0
    with open_frames(cache) as tr:
        for frame in tr:
            t = float(frame.time)
            if t > end_ps + 1e-5:
                break
            assert n < nf and abs(t - n * C['saved_dt_ps']) < 1e-3
            box = np.asarray(frame.box, dtype=float)
            length = np.diag(box)
            assert np.max(abs(box - np.diag(length))) < 1e-6
            if n == 0:
                box0 = length.copy()
            assert np.allclose(length, box0, atol=1e-6, rtol=1e-6)
            xyz = frame.x
            anchor = xyz[an.indices].astype(float)
            internal = xyz[atomidx].astype(float) - anchor[:, None, :]
            internal -= length * np.rint(internal / length)
            com = anchor + (internal * mass[:, :, None]).sum(axis=1)
            cur = np.concatenate([xyz[li.indices], anchor, com])
            if n == 0:
                un = cur.copy()
            else:
                delta = cur - prev
                delta -= length * np.rint(delta / length)
                max_step = max(max_step, float(np.max(abs(delta / length))))
                un += delta
            prev = cur
            xyzout[n] = un
            if abs(t - round(t)) < 1e-5:
                pairs, distance = capped_distance(xyz[li.indices] * 10, xyz[ox.indices] * 10,
                    max(v[1] for v in variants) * 10, box=np.r_[length * 10, [90., 90., 90.]].astype(np.float32), return_distances=True)
                codes = pairs[:, 0] * 100 + oxmap[pairs[:, 1]] if len(pairs) else np.empty(0, int)
                for v, (_, co, oxygens) in enumerate(variants):
                    ids, counts = np.unique(codes[distance <= co * 10], return_counts=True)
                    links = ids[counts >= oxygens]
                    add_pop(pops[v], links)
                    if v == 0:
                        contacts[k, links] = 1
                        if k in [0, 25, 100, 500, 1000]:
                            legacy = np.zeros((101, 101))
                            fast = np.zeros_like(legacy)
                            add_pop_from_codes(legacy, links, 100, 100)
                            add_pop(fast, links)
                            assert np.array_equal(legacy, fast)
                k += 1
                if t / 1000 in C['prefix_ns']:
                    prefixes[str(int(t / 1000))] = pops[0].copy() / k
            n += 1
            if n % 10000 == 0:
                xyzout.flush()
                progress(dest, 'ion_unwrap_and_association', native_frames=n, expected_frames=nf, processed_ns=t / 1000)
    assert n == nf and k == ns
    assert max_step < .45, 'Large native-frame unwrapping increment requires review'
    xyzout.flush()
    progress(dest, 'contact_lifetimes_and_MSD', native_frames=n, association_frames=k)
    marked = np.ascontiguousarray(contacts.T)
    del contacts
    hist, censored = mark_episodes(marked)
    pp = persistence_pops(marked)
    del marked
    pops = np.concatenate([pops / k, pp])
    names = [v[0] for v in variants] + ['O2_RDFmin_persist5ps', 'O2_RDFmin_persist10ps', 'O2_RDFmin_persist20ps']
    ii, jj = np.indices((101, 101))
    assert np.max(abs((pops * ii).sum(axis=(1, 2)) - 100)) < 1e-8
    assert np.max(abs((pops * jj).sum(axis=(1, 2)) - 100)) < 1e-8
    np.savez_compressed(dest / 'cluster_populations.npz', populations=pops, names=names,
                        **{'prefix_' + k: v for k, v in prefixes.items()})
    ids = np.flatnonzero(hist)
    pd.DataFrame({'observed_duration_ps': ids, 'episodes': hist[ids]}).to_csv(dest / 'contact_lifetimes.csv', index=False)
    coord = np.load(dest / 'ion_coordinates_nm.npy', mmap_mode='r')
    t = np.arange(nf) * C['saved_dt_ps'] / 1000
    volume = float(np.prod(box0))
    conv = 1.602176634e-19**2 * 1e16 / (6 * 1.380649e-23 * C['temperature_K'] * volume)
    curves = {}
    for name, start in [('Li', 0), ('TFSI_N', 100), ('TFSI_COM', 200)]:
        curves[name] = chunk_msd(coord[:, start:start + 100])
        progress(dest, 'MSD', species=name)
    a = np.asarray(coord[:, :100], dtype=float).sum(axis=1)
    b = np.asarray(coord[:, 200:], dtype=float).sum(axis=1)
    for name, q in [('collective', a - b), ('cation_collective', a), ('anion_collective', b)]:
        curves[name] = fft_msd(q[:, None, :])
    fits = []
    windows = C['windows_ns'] if end_ps >= 100000 else [['pilot_0p1_0p5ns', .1, .5]]
    for method, lo, hi in windows:
        for name, curve in curves.items():
            f = fit(t, curve, lo, hi)
            f.update(species=name, method=method, kind='full', trajectory_ns=end_ps / 1000)
            if 'collective' in name:
                f['sigma_signed_S_cm'] = f['slope_nm2_per_ns'] * conv
                f.pop('D_cm2s', None)
            fits.append(f)
    # Prefix and independent non-overlapping time-block diagnostics retain signed fits.
    if end_ps >= 100000:
        for kind, start_ns, length_ns in [('prefix', 0, x) for x in C['prefix_ns']] + [('block', x, 20) for x in range(0, 100, 20)]:
            lo = int(round(start_ns * 1000 / C['saved_dt_ps']))
            hi = int(round((start_ns + length_ns) * 1000 / C['saved_dt_ps'])) + 1
            for name, start in [('Li', 0), ('TFSI_N', 100), ('TFSI_COM', 200)]:
                curve = chunk_msd(coord[lo:hi, start:start + 100])
                f = fit(t[:len(curve)], curve, 5, 10)
                fits.append(dict(f, species=name, method='fixed_5_10ns', kind=kind, segment_start_ns=start_ns, trajectory_ns=length_ns))
            curve = fft_msd((a - b)[lo:hi, None, :])
            f = fit(t[:len(curve)], curve, 5, 10)
            f['sigma_signed_S_cm'] = f['slope_nm2_per_ns'] * conv
            f.pop('D_cm2s', None)
            fits.append(dict(f, species='collective', method='fixed_5_10ns', kind=kind, segment_start_ns=start_ns, trajectory_ns=length_ns))
    pd.DataFrame(fits).to_csv(dest / 'transport_fits.csv', index=False)
    np.savez_compressed(dest / 'MSD_full_resolution.npz', lag_ns=t, **curves)
    pd.DataFrame({'lag_ns': t[::20], **{k: v[::20] for k, v in curves.items()}}).to_csv(dest / 'MSD_curves.csv', index=False)
    direct = []
    for lag_ps in ([.5, 100, 500] if end_ps < 100000 else [1, 1000, 10000, 25000, 50000]):
        lag = int(round(lag_ps / C['saved_dt_ps']))
        for species, start in [('Li', 0), ('TFSI_N', 100), ('TFSI_COM', 200)]:
            x = np.asarray(coord[:, start:start + 100], dtype=float)
            value = float(np.mean(np.sum((x[lag:] - x[:-lag])**2, axis=2)))
            ref = float(curves[species][lag])
            err = abs(value - ref) / max(abs(value), 1e-12)
            assert err < 1e-6
            direct.append({'species': species, 'lag_ps': lag_ps, 'direct': value, 'FFT': ref, 'relative_error': err})
        q = a - b
        value = float(np.mean(np.sum((q[lag:] - q[:-lag])**2, axis=1)))
        assert np.isclose(value, curves['collective'][lag], rtol=1e-6, atol=1e-8)
    write(dest / 'direct_sum_QA.json', {'passed': True, 'checks': direct})
    sigma = []
    for method, _, _ in windows:
        speciesfits = {r['species']: r for r in fits if r['kind'] == 'full' and r['method'] == method}
        dl, dn, dc = [speciesfits[k]['D_cm2s'] for k in ['Li', 'TFSI_N', 'TFSI_COM']]
        pref = 1.602176634e-19**2 / (1.380649e-23 * C['temperature_K'] * volume * 1e-21)
        for name, pop in zip(names, pops):
            for marker, da in [('TFSI_N', dn), ('TFSI_COM', dc)]:
                sigma.append({'method': method, 'association': name, 'anion_marker': marker,
                    'sigma_cNE0_signed_S_cm': sigma_from_pop(pop, dl, da, volume, C['temperature_K'], 101),
                    'sigma_NE_signed_S_cm': pref * 100 * (dl + da), 'D_Li_cm2s': dl, 'D_anion_cm2s': da,
                    'positive_self_slopes': dl > 0 and da > 0, 'free_Li_fraction': pop[1, 0] / 100,
                    'free_TFSI_fraction': pop[0, 1] / 100, 'temperature_K': C['temperature_K'], 'V_nm3': volume})
    pd.DataFrame(sigma).to_csv(dest / 'conductivity_by_definition.csv', index=False)
    if C.get('native_windows'):
        thermo = thermodynamics(cache, end_ps)
        np.savetxt(dest / 'thermodynamics.xvg', thermo, header='Time_ps Temperature_K Potential_kJ_mol Pressure_bar')
    else:
        run([GMX, 'energy', '-f', str(cache / 'production.edr'), '-o', str(dest / 'thermodynamics.xvg'),
             '-e', str(end_ps), '-xvg', 'none'], dest / 'energy.log', 'Temperature\nPotential\nPressure\n0\n')
    thermo = np.loadtxt(dest / 'thermodynamics.xvg')
    assert thermo.shape[1] == 4 and np.isfinite(thermo).all()
    # Column ordering is documented in the GROMACS energy log; retain raw series.
    return {'native_frames': n, 'association_frames': k, 'native_dt_ps': C['saved_dt_ps'],
            'cutoff_nm': cutoff, 'V_nm3': volume, 'max_unwrap_step_fraction': max_step,
            'observed_contact_episodes': int(hist.sum()), 'boundary_censored_contact_episodes': int(censored),
            'formal_z': 1, 'TFSI_molecular_COM_mass_model': 'standard atomic masses, source-preserved P3 definition',
            'population_balance_passed': True, 'direct_sum_QA_passed': True, 'final_inference_status': 'diagnostics_only'}
