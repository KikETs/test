"""Independent checks on the completed preparation package; no MD is started."""
import json
import re
from pathlib import Path

from audit_sources import dump, fields, sha, single_float
from prepare_campaign import BASE, require, verify_prepared, write_json, topology_section


def inputrec(text):
    part = text.split("inputrec:\n", 1)[1].split("\ntopology:", 1)[0]
    return [l for l in part.splitlines() if not re.match(r"\s*ld-seed\s*=", l)]


def main():
    manifest = json.loads((BASE / "campaign_manifest.json").read_text())
    audit = json.loads((BASE / "qa/source_audit_60.json").read_text())
    require(manifest["prepared_jobs"] == 180 and manifest["new_packing_count"] == 120,
            "Campaign must contain exactly 60 continuations and 120 new packings")
    new_seeds = []
    reports = []
    for candidate in audit["candidates"]:
        tid = candidate["trajectory_id"]
        root = BASE / "campaign" / ("Traj_%s" % tid)
        old = dump("-s", Path(candidate["raw_root"]) / "md/production/production.tpr")
        rebuilt = dump("-s", root / "source_topology_validation/recompiled_source.tpr")
        a, b = inputrec(old), inputrec(rebuilt)
        diffs = [(x, y) for x, y in zip(a, b) if x != y]
        require(len(a) == len(b) and not diffs,
                "Source MDP versus original production inputrec mismatch: %s %s" % (tid, diffs[:8]))
        coords = []
        for rep in (1, 2, 3):
            p = root / ("packing_%02d" % rep)
            r = verify_prepared(p)
            require(r["trajectory_id"] == tid and r["packing"] == rep, "Job identity mismatch")
            if rep == 1:
                tpr = dump("-s", p / "inputs/continuation_until_100ns.tpr")
                require(topology_section(tpr) == topology_section(old), "Continuation topology changed")
                require(single_float(tpr, "dt") * single_float(tpr, "nsteps") == 100000, "Wrong target")
                require(single_float(dump("-cp", p / "inputs/original_50ns.cpt"), "t") == 50000,
                        "Wrong checkpoint time")
            else:
                new_seeds.append(r["packmol_seed"])
                prod = fields((p / "mdp/production.mdp").read_text())
                require(float(prod["dt"]) * int(prod["nsteps"]) == 100000, "New production not 100 ns")
                require(prod["tinit"] == prod["init-step"] == "0" and prod["gen-vel"] == "no",
                        "Wrong new-production start state")
                require(not (p / "md").exists(), "Dynamics unexpectedly already exist")
                coords.append(r["initial_coordinate_sha256"])
        require(len(set(coords + [candidate["initial_gro_sha256"]])) == 3,
                "Initial configuration hashes are not distinct")
        reports.append({"trajectory_id": tid, "source_inputrec_matches_original_tpr": True,
                        "source_topology_matches_original_tpr": True,
                        "three_distinct_initial_configuration_hashes": True,
                        "continuation_50_to_100_verified": True, "new_production_0_to_100_verified": True})
    require(len(set(new_seeds)) == 120, "Packing seed collision")
    write_json(BASE / "qa/preparation_validation.json", {
        "passed": True, "candidates": 60, "jobs": 180, "unique_new_packmol_seeds": 120,
        "additional_production_ns": 15000, "final_total_production_ns": 18000,
        "independent_new_equilibration_ns": 120 * 6.305,
        "manifest_sha256": sha(BASE / "campaign_manifest.json"), "details": reports,
    })
    print("PASS: all 60 source input records and topologies, 180 jobs, 120 distinct new packing seeds")


if __name__ == "__main__":
    main()
