"""Create a separate immutable campaign; never edit the legacy inputs/results."""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OLD = Path('/home/user/research/iscience_independent_packings_20261020')
sys.path.insert(0, str(BASE / 'vendor_source'))
from audit_sources import dump, fields, sha, single_float
from prepare_campaign import change_mdp, input_fingerprints, require, write_json, verify_prepared

COMMON = {'dt': '0.001000', 'tcoupl': 'v-rescale', 'tau-t': '5.00',
          'lincs-iter': '6', 'lincs-order': '12', 'lincs-warnangle': '20'}


def main():
    require(not (BASE / 'prepared_inventory.json').exists(), 'Preparation already exists')
    audit = json.loads((OLD / 'qa/source_audit_60.json').read_text())
    old_manifest = json.loads((OLD / 'campaign_manifest.json').read_text())
    jobs = []
    eligibility = []
    for ci, row in enumerate(audit['candidates']):
        tid = row['trajectory_id']
        raw = Path(row['raw_root'])
        source = fields((raw / 'mdp/production.mdp').read_text())
        changed = float(source['dt']) == .002
        require(float(source['dt']) in (.001, .002), 'Unexpected original dt')
        if not changed:
            require(all(source[k] == v or (k in {'dt', 'tau-t'} and float(source[k]) == float(v))
                        for k, v in COMMON.items()), 'Continuation MDP differs from common protocol')
        eligibility.append({'trajectory_id': tid, 'original_dt_fs': float(source['dt'])*1000,
                            'action': 'recondition_and_restart' if changed else 'continue_50_to_100'})
        for packing in (1, 2, 3):
            oldroot = OLD / 'campaign' / f'Traj_{tid}' / f'packing_{packing:02d}'
            root = BASE / 'campaign' / f'Traj_{tid}' / f'packing_{packing:02d}'
            require(not root.exists(), 'Existing new job')
            root.mkdir(parents=True)
            (root / 'qa').mkdir()
            oldrecord = verify_prepared(oldroot)
            if packing > 1:
                for d in ('inputs', 'structures', 'topology', 'mdp', 'packmol'):
                    shutil.copytree(oldroot / d, root / d)
                record = dict(oldrecord)
                prod = root / 'mdp/production.mdp'
                prod.write_text(change_mdp(prod.read_text(), {
                    **COMMON, 'nsteps': 100000000, 'tinit': 0, 'init-step': 0,
                    'gen-vel': 'no', 'continuation': 'yes'}))
                eq = fields((root / 'mdp/nvt2.mdp').read_text())
                require(float(eq['dt']) == .001 and eq['tcoupl'] == 'v-rescale'
                        and float(eq['tau-t']) == 5 and float(eq['ref-t']) == 353,
                        'Final equilibration does not match common thermostat')
                record['kind'] = 'independent_new'
                record['mdp_seed_and_time_updates']['production'].update({**COMMON,'nsteps':100000000,
                    'tinit':0,'init-step':0,'gen-vel':'no','continuation':'yes'})
                record['preparation_reused_from'] = str(oldroot)
                require(sha(root/'inputs/packed_topology_order.gro') == oldrecord['initial_coordinate_sha256'],
                        'Frozen independent coordinates changed')
            elif not changed:
                shutil.copytree(oldroot/'inputs', root/'inputs')
                record = dict(oldrecord)
                require(single_float(dump('-cp', root/'inputs/original_50ns.cpt'), 't') == 50000,
                        'Continuation checkpoint not at 50 ns')
                original = dump('-s', root/'inputs/original_50ns.tpr').splitlines()[1:]
                extended = dump('-s', root/'inputs/continuation_until_100ns.tpr').splitlines()[1:]
                diffs = [(a,b) for a,b in zip(original, extended) if a != b]
                require(len(original) == len(extended) and len(diffs) == 1
                        and diffs[0][0].strip().startswith('nsteps'), 'Continuation changed more than duration')
                (root/'qa/continuation_tpr_diff.json').write_text(json.dumps(diffs, indent=2))
            else:
                for d in ('inputs','topology','mdp'):(root/d).mkdir()
                for f in raw.joinpath('topology').iterdir():
                    if f.is_file() and f.suffix in ('.itp','.top','.json'):
                        shutil.copy2(f, root/'topology'/f.name)
                for ext in ('gro','cpt','tpr'):
                    shutil.copy2(raw/f'md/production/production.{ext}', root/f'inputs/original_50ns.{ext}')
                require(sha(root/'inputs/original_50ns.cpt') == row['source_sha256']['md/production/production.cpt'],
                        'Original checkpoint changed')
                seed = 602610000 + ci*10 + packing
                for stage, ns in [('reeq',2), ('production',100)]:
                    updates = {**COMMON, 'nsteps': ns*1000000, 'tinit':0, 'init-step':0,
                               'continuation':'yes','gen-vel':'no','ld-seed':seed+(stage=='production')}
                    (root/'mdp'/f'{stage}.mdp').write_text(change_mdp((raw/'mdp/production.mdp').read_text(), updates))
                record = {'trajectory_id':tid,'packing':packing,'kind':'reconditioned_original',
                          'start_ps':0,'end_ps':100000,'additional_ns':100,
                          'packmol_seed':row['original_packmol_seed'],
                          'initial_natoms':row['initial_natoms'], 'reequilibration_ps':2000,
                          'starting_state_source':str(raw/'md/production'),
                          'initial_coordinate_sha256':sha(root/'inputs/original_50ns.gro'),
                          'original_production_excluded_from_new_100ns':True}
            record['protocol_id'] = 'uniform_1fs_vrescale_tau5_20261021'
            record['state'] = 'prepared_for_uniform_protocol_validation'
            record['fingerprints'] = input_fingerprints(root)
            write_json(root/'prepared.json', record)
            oldjob = next(j for j in old_manifest['jobs'] if j['trajectory_id']==tid and j['packing']==packing)
            # Per-ns compressed output doubles for the old 2 fs group (same 500-step output interval).
            estimate = oldjob['estimated_50ns_xtc_bytes'] * (2 if changed else 1)
            jobs.append({**{k:record[k] for k in ('trajectory_id','packing','kind','start_ps','end_ps','additional_ns','packmol_seed')},
                         'fingerprints':record['fingerprints'], 'prepared_sha256':sha(root/'prepared.json'),
                         'estimated_50ns_xtc_bytes':estimate,
                         **({'original_0_50ns':record['original_0_50ns']} if record['kind']=='continuation' else {})})
        print('prepared',tid,flush=True)
    require(Counter(j['kind'] for j in jobs) == {'continuation':40,'independent_new':120,'reconditioned_original':20},
            'Wrong job-kind counts')
    require(sum(j['additional_ns'] for j in jobs)==16000, 'Wrong production total')
    require(len({j['packmol_seed'] for j in jobs if j['packing']>1})==120, 'Duplicate independent seeds')
    write_json(BASE/'qa/source_audit_60.json',audit)
    write_json(BASE/'qa/continuation_eligibility.json',eligibility)
    write_json(BASE/'prepared_inventory.json',{'jobs':jobs,'additional_production_ns':16000,
              'legacy_manifest_sha256':sha(OLD/'campaign_manifest.json'), 'common_mdp':COMMON})
    print('PASS prepared 180 jobs; 40 exact continuations, 20 reconditioned originals, 120 independent packings')

if __name__ == '__main__': main()
