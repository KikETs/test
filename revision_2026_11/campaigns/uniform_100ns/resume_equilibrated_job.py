"""Run the reviewed Traj_964992 packing 3 production from preserved equilibration."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import run_campaign_job as run
from audit_sources import sha
from prepare_campaign import require

BASE = Path(__file__).resolve().parents[1]
READY = 'ready_for_production_after_equilibration'


def verify_plan(tid, packing):
    require((tid, packing) == (964992, 3), 'Outside reviewed handoff scope')
    root = run.job_root(tid, packing)
    key = 'Traj_%d/packing_%02d' % (tid, packing)
    manifest = BASE / 'campaign_manifest.json'
    valid = json.loads((BASE / 'qa/preparation_validation.json').read_text())
    require(valid['passed'] and valid['manifest_sha256'] == sha(manifest), 'Preparation gate changed')
    job = next(j for j in json.loads(manifest.read_text())['jobs']
               if (j['trajectory_id'], j['packing']) == (tid, packing))
    run.verify_assignment(job)
    record = run.verify_prepared(root)
    require(sha(root / 'prepared.json') == job['prepared_sha256']
            and record['fingerprints'] == job['fingerprints'], 'Prepared inputs changed')
    plan_path = root / 'qa/production_recovery_20261113.json'
    gate = json.loads((BASE / 'qa/release_gate.json').read_text())
    require(gate.get('completed_equilibration_handoffs', {}).get(key) == sha(plan_path),
            'Completed equilibration handoff is not pinned')
    plan = json.loads(plan_path.read_text())
    require(plan['passed'] and plan['key'] == key and plan['scientific_inputs_unchanged'],
            'Equilibration review did not pass')
    require(plan['production_start_ps'] == 0 and plan['production_end_ps'] == 100000,
            'Production time bounds changed')
    require([x['stage'] for x in plan['stage_checks']] == run.EQ_ORDER,
            'Missing equilibration stages')
    for rel, digest in plan['files_sha256'].items():
        path = root / rel
        require(root.resolve() in path.resolve().parents and sha(path) == digest,
                'Reviewed input changed: ' + rel)
    run.finish_stage(root / 'md/nvt2', 'nvt2', 800)
    return root, record


def run_production(tid, packing):
    root, record = verify_plan(tid, packing)
    require(json.loads((root / 'status.json').read_text())['state'] == READY,
            'Handoff is not ready')
    require(not (root / 'md/production').exists(), 'Production output already exists')
    with (BASE / 'gpu_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.state(root, 'starting', worker_pid=os.getpid(), preserved_equilibration=True)
        try:
            run.equilibrium_checks(root, record)
            folder, tpr = run.compile_stage(root, 'production', root / 'md/nvt2/nvt2.gro',
                                             root / 'md/nvt2/nvt2.cpt')
            run.run_mdrun(root, folder, 'production', tpr)
            run.finish_stage(folder, 'production', 100000)
            run.check_xtc(folder / 'production.xtc', 0, 100000, root / 'qa/production_xtc_check.log')
            run.make_archive_manifest(root, record)
        except BaseException as exc:
            run.state(root, 'failed_requires_review', error=str(exc),
                      traceback=traceback.format_exc(), worker_pid=os.getpid(), outputs_retained=True)
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['check', 'start', 'run'])
    ap.add_argument('--id', type=int, required=True)
    ap.add_argument('--packing', type=int, required=True)
    args = ap.parse_args()
    if args.action == 'run':
        run_production(args.id, args.packing)
        return
    root, _ = verify_plan(args.id, args.packing)
    if args.action == 'check':
        print(json.dumps({'passed': True, 'trajectory_id': args.id, 'packing': args.packing}))
        return
    require(json.loads((root / 'status.json').read_text())['state'] == READY, 'Handoff is not queued')
    with (root / 'equilibrated_worker.log').open('x') as out:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run',
                                 '--id', str(args.id), '--packing', str(args.packing)],
                                cwd=BASE, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps({'worker_pid': proc.pid}), flush=True)


if __name__ == '__main__':
    main()
