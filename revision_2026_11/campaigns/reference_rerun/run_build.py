"""Build and equilibrate the 26 reference polymers, leaving production inputs at nvt2."""
from dataclasses import replace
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
    'md_stop_after_stage': 'nvt2',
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
    early = sys.argv[1:2] == ['--prepared']
    only = sys.argv[2:] if early else sys.argv[1:]
    if early and not only:
        raise SystemExit('--prepared requires trajectory IDs from the completed preparation phase')
    config = config_from_cfg({**CFG, 'start_phase': 'packmol'} if early else CFG, work_root=W)
    if early:
        work = W / 'qa/early-build'
        results = work / 'results'
        results.mkdir(parents=True, exist_ok=True)
        config = replace(config, out_dir=work, results_dir=results,
                         pipeline_py=work / 'gromacs_new_pipeline_importable.py')
    print_batch_environment(config)
    man = pd.read_csv(W / 'results' / 'reference_rerun_manifest_26.csv')
    if only:
        man = man[man['Trajectory ID'].astype(str).isin(only)]
    print('building', len(man), 'reference systems', flush=True)
    run_df = run_batch_pipeline(man, config=config)
    run_df.to_csv(config.results_dir / ('build_status_pilot.csv' if only else 'build_status.csv'), index=False)
    print(run_df[[c for c in ['Trajectory ID', 'sample_group', 'status'] if c in run_df.columns]].to_string(index=False))
