"""Apply bounded, recorded changes to the previously tested single-job worker."""
from pathlib import Path
import difflib
import json

BASE=Path(__file__).resolve().parents[1]


def replace_once(text, before, after):
    assert text.count(before)==1, ('Unexpected source match count',before,text.count(before))
    return text.replace(before,after)


def main():
    source=BASE/'vendor_source'; target=BASE/'scripts'; diffs=[]
    for name in ['audit_sources.py','prepare_campaign.py','run_campaign_job.py']:
        original=(source/name).read_text(); text=original
        if name=='prepare_campaign.py':
            text=replace_once(text,'BASE = Path("/home/user/research/iscience_independent_packings_20261020")',
                              'BASE = Path(__file__).resolve().parents[1]')
            # The authorized common thermostat changes tau-t=2 to 5 for the old 20 candidates.
            # Keep the same explicit 0.2% VBT bound and unchanged charge guard.
            text=replace_once(text,'    baseline_q = total_charge(baseline)',
                '    baseline_q = total_charge(baseline)\n    new_mdp = fields(Path(args[args.index("-f") + 1]).read_text())\n'
                '    common_production = Path(args[args.index("-f") + 1]).stem in ("production", "reeq", "pilot", "control")\n'
                '    common_production = common_production and new_mdp.get("tcoupl") == "v-rescale" and float(new_mdp.get("tau-t", 0)) == 5 and float(new_mdp.get("ref-t", 0)) == 353')
            before='                    re.search(r"(?m)^\\s*ref-t:\\s*" + re.escape(temp[1]) + r"\\s*$", baseline) is not None and\n                    re.search(r"(?m)^\\s*tau-t:\\s*5\\s*$", baseline) is not None and\n                    single_float(baseline, "verlet-buffer-tolerance") == 0.005,'
            after='                    (common_production or (re.search(r"(?m)^\\s*ref-t:\\s*" + re.escape(temp[1]) + r"\\s*$", baseline) is not None and\n                    re.search(r"(?m)^\\s*tau-t:\\s*5\\s*$", baseline) is not None)) and\n                    single_float(baseline, "verlet-buffer-tolerance") == 0.005,'
            text=replace_once(text,before,after)
            text=text.replace('Original-stage temperature/tau_t/VBT preserved; bound %s percent',
                              'Verified source stage or authorized common-production thermostat; VBT bound %s percent')
        if name=='run_campaign_job.py':
            text=replace_once(text,'def now():',
                'from uniform_support import validate_tpr, verify_assignment, energy_gate\n'
                'NODE_CONFIG = json.loads((BASE / "node_config.json").read_text())\n'
                'THREADS = str(NODE_CONFIG["omp_threads"])\n\ndef now():')
            text=text.replace('"-ntomp", "16"','"-ntomp", THREADS').replace('"OMP_NUM_THREADS": "16"','"OMP_NUM_THREADS": THREADS')
            text=replace_once(text,'    source_stage = "em" if stage == "em2" else stage',
                              '    source_stage = "production" if stage == "reeq" else ("em" if stage == "em2" else stage)')
            text=replace_once(text,'    if stage == "production":\n        require',
                '    if stage in ("production", "reeq"):\n        validate_tpr(tpr, 100000 if stage == "production" else 2000)\n    if stage == "production":\n        require')
            text=replace_once(text,'def run_job(tid, packing):',
                'def run_reconditioned(root, record):\n'
                '    folder, tpr = compile_stage(root, "reeq", root / "inputs/original_50ns.gro", root / "inputs/original_50ns.cpt")\n'
                '    coords = run_mdrun(root, folder, "reeq", tpr)\n'
                '    finish_stage(folder, "reeq", 2000)\n'
                '    energy_gate(folder, "reeq", record["initial_natoms"], 1000)\n'
                '    folder, tpr = compile_stage(root, "production", coords, folder / "reeq.cpt")\n'
                '    run_mdrun(root, folder, "production", tpr)\n'
                '    finish_stage(folder, "production", 100000)\n\n\ndef run_job(tid, packing):')
            text=replace_once(text,'    job = match[0]\n    record = verify_prepared(root)',
                '    job = match[0]\n    verify_assignment(job)\n    record = verify_prepared(root)\n'
                '    require(sha(root / "prepared.json") == job["prepared_sha256"] and record["fingerprints"] == job["fingerprints"], "Prepared record differs from frozen manifest")')
            text=replace_once(text,'    elif args.action == "start":\n        require',
                '    elif args.action == "start":\n'
                '        jobs = json.loads((BASE / "campaign_manifest.json").read_text())["jobs"]\n'
                '        matches = [j for j in jobs if j["trajectory_id"] == args.id and j["packing"] == args.packing]\n'
                '        require(len(matches) == 1, "Job absent from manifest")\n'
                '        verify_assignment(matches[0])\n'
                '        require(sha(root / "prepared.json") == matches[0]["prepared_sha256"], "Prepared record changed")\n'
                '        verify_prepared(root)\n'
                '        require')
            text=replace_once(text,'    needed = job["estimated_50ns_xtc_bytes"] * (3.0 if packing != 1 else 1.5) + 5 * 1024**3',
                '    needed = job["estimated_50ns_xtc_bytes"] * (1.5 if record["kind"] == "continuation" else 3.0) + 20 * 1024**3')
            text=replace_once(text,'            if record["kind"] == "continuation":\n                src',
                '            if record["kind"] == "continuation":\n                validate_tpr(root / "inputs/continuation_until_100ns.tpr", 100000)\n                src')
            text=replace_once(text,'            else:\n                run_new(root, record)',
                '            elif record["kind"] == "reconditioned_original":\n                run_reconditioned(root, record)\n                check_xtc(root / "md/production/production.xtc", 0, 100000, root / "qa/production_xtc_check.log")\n            else:\n                run_new(root, record)')
            text=replace_once(text,'else "New independent packing, production 0-100 ns"}',
                'else ("Retained original packing, common-protocol re-equilibration, new production 0-100 ns" if record["kind"] == "reconditioned_original" else "New independent packing, production 0-100 ns"),\n'
                '              "protocol_id": record["protocol_id"], "assigned_host": NODE_CONFIG["host_id"],\n'
                '              "campaign_manifest_sha256": sha(BASE / "campaign_manifest.json")}')
        (target/name).write_text(text)
        diffs.extend(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='vendor/'+name,tofile='runtime/'+name))
    (BASE/'qa/runtime_diff.patch').write_text(''.join(diffs))
    print('Runtime built; simulation release remains gated')

if __name__=='__main__':main()
