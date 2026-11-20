"""cNE0 analysis of the 26-reference re-run with the frozen non-P4 estimators (engine.py sha e787f49c...,
numerics.py sha 27dc004e...). engine_ref.py differs from engine.py only where the original hard-codes the
100 ns / 0.5 ps layout (window list, direct-sum QA lags); see engine_ref.diff.
usage: run_ref_cne0.py <trajectory_id> <a|b>"""
import json, sys, time, copy, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine_ref as E
from sources import Run

ROOT = Path('/home/user/research/iscience_reference_rerun_20261118')
BASE = json.loads((HERE.parent / 'protocol.json').read_text())
PROTO = {
    'a': dict(folder='md/production', name='production', dt=0.5, end=100000.0,
              windows=BASE['windows_ns'], prefix=BASE['prefix_ns'], lags=[1, 1000, 10000, 25000, 50000]),
    'b': dict(folder='oldstyle', name='prod_old', dt=1.0, end=50000.0,
              windows=[['full_0_50ns_compatibility_diagnostic', 0, 50], ['fixed_5_20ns', 5, 20],
                       ['fixed_10_25ns', 10, 25], ['fixed_10_50ns', 10, 50]],
              prefix=[25, 50], lags=[1, 1000, 10000, 25000]),
}

def main(tid, p):
    q = PROTO[p]
    C = copy.deepcopy(BASE)
    C.update(saved_dt_ps=q['dt'], rdf_dt_ps=q['dt'], production_ps=q['end'], windows_ns=q['windows'],
             prefix_ns=q['prefix'], direct_lags_ps=q['lags'], native_windows=True)
    E.C = C
    run = Run(ROOT / 'runs' / f'Traj_{tid}' / q['folder'], q['name'], q['dt'])
    dest = ROOT / 'analysis_cne0' / 'results' / f'Traj_{tid}' / p
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'run_info.json').exists():
        print('already done', tid, p); return
    t0 = time.time()
    try:
        info = E.analyze(run, dest, q['end'])
        info.update(trajectory_id=tid, protocol=p, frames_read=run.last_stream.get('frames'),
                    wall_s=round(time.time() - t0), engine='engine_ref.py (frozen estimators)', status='ok')
        E.write(dest / 'run_info.json', info)
        print('ok', tid, p, round(time.time() - t0), 's', flush=True)
    except Exception as exc:
        E.write(dest / 'run_error.json', {'trajectory_id': tid, 'protocol': p, 'error': repr(exc),
                                          'traceback': traceback.format_exc()})
        print('FAILED', tid, p, repr(exc), flush=True)
        raise

if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
