"""Reference re-run, protocol (a): build, equilibrate and run new-protocol production for the 26 selected
reference polymers with the original batch pipeline (PySoftK -> Packmol -> ACPYPE/GAFF2 -> staged
equilibration -> 100 ns NVT, 1 fs, V-rescale tau_T 5 ps, LINCS 6/12/20). The pipeline does not honour a
stop-after-stage option, so production (a) runs here; protocol (b) (2 fs, Nose-Hoover tau_T 2 ps, 50 ns) is
started by run_oldstyle.py from the same nvt2 end state.
Run from the work root:  ~/anaconda3/envs/MD/bin/python run_build.py"""
import sys
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
from batch_utils import config_from_cfg, print_batch_environment, run_batch_pipeline

CFG = {
    'batch_python': str(Path.home() / 'anaconda3/envs/MD/bin/python'),
    'local_pysoftk_root': str(W),
    'shared_cache_root': str(W / 'shared_cache'),
    'start_phase': 'pysoftk',
    'max_attempts': 3,
    'max_parallel_traj': 1,
    'physical_cores': 16,
    'gromacs_ntomp': 16,
    'phase_cpu_workers': 4,
    'pysoftk_phase_workers': 8,
    'fast_pysoftk': True,
    # composition and charges: same as the original reference construction (manifest DP, density, molality)
    'n_chains': None,
    'li_tfsi_pairs': 100,
    'auto_update_n_chains': True,
    'molality_basis': 'mixture',
    'tfsi_charge_model': 'lammps_fq07',
    'li_charge_scale': 0.7,
    'anion_charge_scale': 0.7,
    # equilibration schedule and production protocol (a)
    'nvt1_variant': 'short',
    'nvt1_short_ps': 200.0,
    'production_total_ns': 100.0,
    'production_replicas': 1,
    'production_dt_fs': 1.0,
    'production_ntomp': 16,
    'production_tcoupl': 'v-rescale',
    'production_tau_t': 5.0,
    'production_lincs_iter': 6,
    'production_lincs_order': 12,
    'production_lincs_warnangle': 20,
    'allow_cpu_fallback': False,
    'resume_existing': True,
    'force_restart': False,
    'force_rerun_from_start_phase': False,
    'force_rebuild_pipeline': False,
    'tqdm_mode': 'text',
}

if __name__ == '__main__':
    config = config_from_cfg(CFG, work_root=W)
    print_batch_environment(config)
    man = pd.read_csv(W / 'results' / 'reference_rerun_manifest_26.csv')
    only = sys.argv[1:]  # optional trajectory IDs for a pilot
    if only:
        man = man[man['Trajectory ID'].astype(str).isin(only)]
    print('building', len(man), 'reference systems', flush=True)
    run_df = run_batch_pipeline(man, config=config)
    run_df.to_csv(W / 'results' / ('build_status_pilot.csv' if only else 'build_status.csv'), index=False)
    print(run_df[[c for c in ['Trajectory ID', 'sample_group', 'status'] if c in run_df.columns]].to_string(index=False))
