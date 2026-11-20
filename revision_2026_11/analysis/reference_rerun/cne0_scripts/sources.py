"""Single-file sources for the reference re-run (replaces the archive-based sources.py of the
non-P4 postprocessing batch; the estimators in engine_ref.py are unchanged).
A run is one production.xtc/edr (protocol a: 1 fs, 0.5 ps frames, 100 ns) or prod_old.xtc/edr
(protocol b: 2 fs, 1 ps frames, 50 ns). Every frame time is checked against the exact grid."""
from contextlib import contextmanager
from pathlib import Path
import subprocess, tempfile
import numpy as np

GMX = '/usr/local/gromacs/bin/gmx'


class Run:
    def __init__(self, folder, name, dt_ps):
        self.folder = Path(folder)
        self.gro = self.folder / f'{name}.gro'
        self.xtc = self.folder / f'{name}.xtc'
        self.edr = self.folder / f'{name}.edr'
        self.dt = dt_ps
        for p in (self.gro, self.xtc, self.edr):
            assert p.is_file(), p
        self.last_stream = {}


def stream(run):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    count = 0
    try:
        with XTCFile(str(run.xtc), 'r') as tr:
            for frame in tr:
                t = float(frame.time)
                assert abs(t - count * run.dt) < 1e-3, f'Missing/overlapping frame: expected {count * run.dt} ps, found {t} ps'
                count += 1
                yield frame
    finally:
        run.last_stream = {'frames': count}


@contextmanager
def open_frames(run):
    gen = stream(run)
    try:
        yield gen
    finally:
        gen.close()


def thermodynamics(run, end_ps):
    """Time, Temperature, Potential, Pressure from gmx energy (columns reordered by legend)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'e.xvg'
        subprocess.run([GMX, 'energy', '-f', str(run.edr), '-o', str(out), '-e', str(end_ps)],
                       input='Temperature\nPotential\nPressure\n0\n', text=True, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        legends, rows = [], []
        for line in out.read_text().splitlines():
            if line.startswith('@ s') and 'legend' in line:
                legends.append(line.split('"')[1])
            elif line and line[0] not in '#@':
                rows.append([float(v) for v in line.split()])
    a = np.array(rows)
    idx = [1 + legends.index(k) for k in ['Temperature', 'Potential', 'Pressure']]
    a = np.column_stack([a[:, 0]] + [a[:, i] for i in idx])
    a = a[a[:, 0] <= end_ps + .001]
    assert np.isfinite(a).all() and abs(a[0, 0]) < .001 and abs(a[-1, 0] - end_ps) < 1.01, 'Incomplete energy span'
    return a
