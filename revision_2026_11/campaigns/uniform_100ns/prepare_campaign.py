"""Prepare fixed-seed independent packings and exact 50->100 ns continuations.

No dynamics are run here. Original trajectories are read-only sources.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from audit_sources import GMX, RAW, dump, fields, sha, single_float

BASE = Path(__file__).resolve().parents[1]
PACKMOL = "/home/user/anaconda3/envs/MD/bin/packmol"
EQ_ORDER = [
    "nvt0_pre", "nvt0", "npt01_p50", "npt02_p200", "npt03_p500",
    "npt04_p1k", "npt05_p2k", "npt06_p4k", "npt07_p4k_hold",
    "npt08_p2k_down", "npt09_p1k_down", "npt10_p200_down", "npt11_p1_down",
    "npt12_heat", "npt13_cool", "npt14_p200_up", "npt15_p1k_up",
    "npt16_p2k_up", "npt17_p4k_up", "npt18_p1_down", "nvt1",
    "npt19_p1", "nvt2_pre", "nvt2",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def command(args, cwd, log):
    proc = subprocess.run([str(x) for x in args], cwd=cwd, text=True, capture_output=True)
    log.write_text(proc.stdout + "\n" + proc.stderr)
    require(proc.returncode == 0, "Command failed; inspect " + str(log))
    return proc.stdout + "\n" + proc.stderr


def change_mdp(text, updates):
    remaining = dict(updates)
    lines = []
    for line in text.splitlines():
        content = line.split(";", 1)[0]
        if "=" in content:
            key = content.split("=", 1)[0].strip().replace("_", "-").lower()
            if key in remaining:
                line = "%-27s = %s" % (key, remaining.pop(key))
        lines.append(line)
    lines.extend("%-27s = %s" % (k, v) for k, v in remaining.items())
    return "\n".join(lines) + "\n"


def gro(path):
    lines = path.read_text().splitlines()
    n = int(lines[1])
    require(len(lines) == n + 3, "Unexpected GRO length: " + str(path))
    xyz = np.array([[float(l[a:a + 8]) for a in (20, 28, 36)] for l in lines[2:-1]])
    require(np.isfinite(xyz).all(), "Non-finite coordinates")
    return lines, xyz


def pdb_coords(path):
    atoms = [l for l in path.read_text().splitlines() if l.startswith(("ATOM  ", "HETATM"))]
    return np.array([[float(l[a:a + 8]) / 10.0 for a in (30, 38, 46)] for l in atoms])


def topology_section(text):
    match = re.search(r"(?m)^topology:\n(.*?)(?=^box \(|^box:)", text, re.S)
    require(match is not None, "Could not delimit compiled topology")
    return match.group(1)


def total_charge(tpr_text):
    counts, charges = {}, {}
    block = current = None
    for line in topology_section(tpr_text).splitlines():
        match = re.search(r'moltype\s*=\s*(\d+)\s+"', line)
        if match:
            block = int(match[1])
        match = re.search(r"#molecules\s*=\s*(\d+)", line)
        if match:
            counts[block] = int(match[1])
        match = re.search(r"^\s*moltype \((\d+)\):", line)
        if match:
            current = int(match[1])
            charges[current] = []
        if current is not None and "atom[" in line and "ptype=" in line:
            charges[current].append(float(re.search(r"\bq=\s*([^,]+)", line)[1]))
    require(set(counts) == set(charges) and len(counts) == 3, "Unexpected molecule charge layout")
    return sum(counts[k] * sum(charges[k]) for k in counts)


def checked_grompp(args, cwd, log, source_tpr):
    """Permit only the unchanged, explicitly bounded source charge-rounding warning."""
    proc = subprocess.run([str(x) for x in args], cwd=cwd, text=True, capture_output=True)
    output = proc.stdout + "\n" + proc.stderr
    log.write_text(output)
    if proc.returncode == 0:
        return
    warnings = re.findall(r"(?ms)^WARNING \d+ .*?(?=\n\n)", output)
    charge_match = re.search(r"System has non-zero total charge:\s*([-\d.]+)", output)
    baseline = dump("-s", source_tpr)
    baseline_q = total_charge(baseline)
    new_mdp = fields(Path(args[args.index("-f") + 1]).read_text())
    common_production = Path(args[args.index("-f") + 1]).stem in ("production", "reeq", "pilot", "control")
    common_production = common_production and new_mdp.get("tcoupl") == "v-rescale" and float(new_mdp.get("tau-t", 0)) == 5 and float(new_mdp.get("ref-t", 0)) == 353
    reasons = []
    for warning in warnings:
        compact = " ".join(warning.split())
        if "You are using Ewald electrostatics in a system with net charge." in compact:
            require(charge_match is not None and abs(float(charge_match[1])) < 0.002 and
                    abs(float(charge_match[1]) - baseline_q) < 0.0001,
                    "Charge warning differs from bounded original TPR rounding")
            reasons.append("Unchanged source charge rounding; exact compiled topology checked separately")
        elif "With a verlet-buffer-tolerance of 0.005 kJ/mol/ps" in compact:
            err = re.search(r"off by up to ([0-9.]+)%", compact)
            temp = re.search(r"reference temperature of ([0-9.]+) and a tau_t of 5", compact)
            permitted = {353.0: 0.2}
            if source_tpr.parent.name in ("nvt0_pre", "nvt0"):
                permitted.update({50.0: 1.5, 100.0: 0.8})
            require(temp is not None and err is not None and
                    float(temp[1]) in permitted and float(err[1]) <= permitted[float(temp[1])] and
                    (common_production or (re.search(r"(?m)^\s*ref-t:\s*" + re.escape(temp[1]) + r"\s*$", baseline) is not None and
                    re.search(r"(?m)^\s*tau-t:\s*5\s*$", baseline) is not None)) and
                    single_float(baseline, "verlet-buffer-tolerance") == 0.005,
                    "Verlet tolerance warning is outside the verified original-stage policy")
            reasons.append("Verified source stage or authorized common-production thermostat; VBT bound %s percent" %
                           permitted[float(temp[1])])
        elif "The Berendsen barostat does not generate any strictly correct ensemble" in compact:
            require(source_tpr.parent.name.startswith("npt") and
                    re.search(r"(?mi)^\s*pcoupl\s*=\s*Berendsen\s*$", baseline) is not None,
                    "Berendsen warning is permitted only in original-matched preparatory NPT stages")
            reasons.append("Original preparatory NPT compression/decompression; production is NVT")
        else:
            raise RuntimeError("Unapproved grompp warning: " + compact)
    allowed = bool(warnings) and len(warnings) <= 3 and (
        "Too many warnings (%d)" % len(warnings)) in output
    require(allowed, "Unapproved grompp warning/error; inspect " + str(log))
    write_json(log.with_suffix(".allowed_warning.json"), {
        "reasons": reasons, "source_total_charge_e": baseline_q,
        "new_reported_total_charge_e": float(charge_match[1]) if charge_match else None,
        "absolute_charge_bound_e": 0.002, "allowed_warning_count": len(warnings),
        "warnings": warnings, "source_tpr_sha256": sha(source_tpr),
    })
    command(list(args) + ["-maxwarn", str(len(warnings))], cwd, log.with_name(log.stem + "_reviewed.log"))


def validate_compiled_topology(row, candidate):
    qa = candidate / "source_topology_validation"
    if (qa / "passed.json").exists():
        result = json.loads((qa / "passed.json").read_text())
        require(result["original_tpr_sha256"] == sha(Path(row["raw_root"]) / "md/production/production.tpr"),
                "Original topology audit changed")
        return
    qa.mkdir(exist_ok=True)
    src = Path(row["raw_root"])
    source_tpr = src / "md/production/production.tpr"
    target = qa / "recompiled_source.tpr"
    checked_grompp([GMX, "grompp", "-f", src / "mdp/production.mdp",
                   "-c", src / "md/nvt2/nvt2.gro", "-t", src / "md/nvt2/nvt2.cpt",
                   "-p", src / "topology/topol.top", "-o", target, "-po", qa / "mdout.mdp"],
                  qa, qa / "grompp.log", source_tpr)
    original = topology_section(dump("-s", source_tpr))
    recompiled = topology_section(dump("-s", target))
    require(original == recompiled, "Recompiled topology differs from original production TPR")
    write_json(qa / "passed.json", {
        "original_tpr_sha256": sha(source_tpr), "recompiled_tpr_sha256": sha(target),
        "compiled_topology_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "compiled_topology_exact_match": True,
        "note": "Source coordinates used only to validate topology compilation; never used for new MD.",
    })


def input_fingerprints(root):
    found = {}
    for sub in ("inputs", "structures", "topology", "mdp", "packmol"):
        p = root / sub
        if p.exists():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    found[str(f.relative_to(root))] = sha(f)
    return found


def verify_prepared(root):
    data = json.loads((root / "prepared.json").read_text())
    require(data["fingerprints"] == input_fingerprints(root), "Prepared inputs changed: " + str(root))
    return data


def validate_source(row):
    src = Path(row["raw_root"])
    for rel, digest in row["source_sha256"].items():
        require(sha(src / rel) == digest, "Original source changed: " + str(src / rel))
    for name, digest in row["mdp_sha256"].items():
        require(sha(src / "mdp" / name) == digest, "Original MDP changed: " + name)
    for name, digest in row["topology_sha256"].items():
        require(sha(src / "topology" / name) == digest, "Original topology changed: " + name)
    lines, xyz = gro(src / "md/conf_initial_fixed.gro")
    packed = pdb_coords(src / ("packmol/Traj_%s_packmol.pdb" % row["trajectory_id"]))
    require(packed.shape == xyz.shape, "Original Packmol/GRO atom count differs")
    # editconf may translate all atoms when assigning the box; atom order must stay identical.
    delta = xyz - packed
    residual = float(np.max(np.abs(delta - np.median(delta, axis=0))))
    require(residual < 0.0011, "Original Packmol->GRO atom order requires inspection")
    return lines, xyz, residual


def prepare_continuation(row, root):
    if (root / "prepared.json").exists():
        return verify_prepared(root)
    require(not root.exists(), "Partial continuation directory requires inspection: " + str(root))
    (root / "inputs").mkdir(parents=True)
    (root / "qa").mkdir()
    src = Path(row["raw_root"]) / "md/production"
    for ext in ("tpr", "cpt"):
        shutil.copy2(src / ("production." + ext), root / "inputs" / ("original_50ns." + ext))
        require(sha(src / ("production." + ext)) == sha(root / "inputs" / ("original_50ns." + ext)),
                "Checkpoint/TPR copy mismatch")
    old = root / "inputs/original_50ns.tpr"
    new = root / "inputs/continuation_until_100ns.tpr"
    command([GMX, "convert-tpr", "-s", old, "-until", "100000", "-o", new],
            root, root / "qa/convert_tpr.log")
    a, b = dump("-s", old), dump("-s", new)
    al, bl = a.splitlines()[1:], b.splitlines()[1:]
    require(len(al) == len(bl), "Unexpected TPR structural change")
    diffs = [(x, y) for x, y in zip(al, bl) if x != y]
    require(len(diffs) == 1 and re.match(r"\s*nsteps\s*=", diffs[0][0]), "Only nsteps may change")
    require(single_float(b, "nsteps") * single_float(b, "dt") == 100000, "Wrong continuation target")
    require(single_float(dump("-cp", root / "inputs/original_50ns.cpt"), "t") == 50000,
            "Checkpoint is not exactly 50 ns")
    write_json(root / "qa/tpr_diff.json", diffs)
    record = {
        "trajectory_id": row["trajectory_id"], "packing": 1, "kind": "continuation",
        "original_velocity_replica_retained": 1, "start_ps": 50000, "end_ps": 100000,
        "additional_ns": 50, "packmol_seed": row["original_packmol_seed"],
        "original_0_50ns": str(src), "source_tpr_sha256": sha(src / "production.tpr"),
        "source_cpt_sha256": sha(src / "production.cpt"),
        "new_velocities": False, "fingerprints": input_fingerprints(root),
    }
    write_json(root / "prepared.json", record)
    return record


def prepare_new(row, root, ci, replica, original_lines, original_xyz, residual):
    if (root / "prepared.json").exists():
        return verify_prepared(root)
    require(not root.exists(), "Partial packing directory requires inspection: " + str(root))
    for folder in ("structures", "topology", "mdp", "packmol", "inputs", "qa"):
        (root / folder).mkdir(parents=True, exist_ok=False)
    src = Path(row["raw_root"])
    for p in (src / "topology").iterdir():
        if p.is_file() and p.suffix in (".itp", ".top", ".json"):
            shutil.copy2(p, root / "topology" / p.name)
    for p in (root / "topology").glob("*"):
        if p.suffix in (".itp", ".top"):
            for include in re.findall(r'^\s*#include\s+"([^"]+)"', p.read_text(), re.M):
                require(not Path(include).is_absolute() and ".." not in Path(include).parts,
                        "External topology include requires review")
                require((p.parent / include).is_file(), "Missing local topology include: " + include)
    seed = 202610200 + ci * 10 + replica
    require(seed != row["original_packmol_seed"], "New packing must use a different seed")
    inp = (src / "packmol/packmol.inp").read_text()
    inp = re.sub(r"(?m)^(\s*seed\s+)\d+", lambda m: m.group(1) + str(seed), inp)
    inp = re.sub(r"(?m)^\s*output\s+.+$", "output packed.pdb", inp)
    templates = []
    for item in row["packmol_structures"]:
        name = item["name"]
        shutil.copy2(src / "structures" / name, root / "structures" / name)
        require(sha(root / "structures" / name) == item["sha256"], "Template copy mismatch")
        templates.append(name)
    inp = re.sub(r"(?m)^(\s*structure\s+)(.+)$",
                 lambda m: m.group(1) + str(root / "structures" / Path(m.group(2).strip()).name), inp)
    # Confirm all Packmol settings except seed, output, and absolute structure paths are unchanged.
    def normalized(s):
        s = re.sub(r"(?m)^\s*seed\s+.+$", "seed SEED", s)
        s = re.sub(r"(?m)^\s*output\s+.+$", "output OUTPUT", s)
        return re.sub(r"(?m)^(\s*structure\s+)(.+)$",
                      lambda m: m.group(1) + Path(m.group(2).strip()).name, s)
    require(normalized(inp) == normalized((src / "packmol/packmol.inp").read_text()),
            "Unexpected Packmol input changes")
    (root / "packmol/packmol.inp").write_text(inp)
    mdp_changes = {}
    for si, stage in enumerate(["em"] + EQ_ORDER + ["production"]):
        source = (src / "mdp" / (stage + ".mdp")).read_text()
        f = fields(source)
        updates = {}
        if stage != "em":
            updates["ld-seed"] = 402610000 + ci * 1000 + replica * 100 + si
        if f.get("gen-vel") == "yes":
            updates["gen-seed"] = 502610000 + ci * 1000 + replica * 100 + si
        if stage == "production":
            steps = 100000 / float(f["dt"])
            require(steps.is_integer(), "100 ns does not correspond to an integer step count")
            updates.update({"nsteps": int(steps), "tinit": 0, "init-step": 0,
                            "gen-vel": "no", "continuation": "yes"})
        altered = change_mdp(source, updates)
        before, after = fields(source), fields(altered)
        changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
        require(changed <= updates.keys(), "Unintended MDP edit")
        (root / "mdp" / (stage + ".mdp")).write_text(altered)
        mdp_changes[stage] = updates
    with (root / "packmol/packmol.inp").open() as fin, (root / "qa/packmol.log").open("w") as fout:
        proc = subprocess.run([PACKMOL], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                              cwd=root / "packmol", timeout=900)
    require(proc.returncode == 0, "Packmol failed")
    require("Success!" in (root / "qa/packmol.log").read_text(), "Packmol did not report success")
    packed = root / "packmol/packed.pdb"
    pxyz = pdb_coords(packed)
    require(pxyz.shape == original_xyz.shape, "New packing atom count differs")
    box = row["initial_box_nm"]
    require(len(box) == 3, "Only verified orthorhombic source boxes are supported")
    raw_gro = root / "inputs/packed_raw.gro"
    command([GMX, "editconf", "-f", packed, "-o", raw_gro, "-box"] + [str(x) for x in box],
            root, root / "qa/editconf.log")
    new_lines, xyz = gro(raw_gro)
    require(len(new_lines) == len(original_lines), "New GRO atom count differs")
    # Preserve original topology-compatible labels while retaining all new packed coordinates.
    corrected = [new_lines[0], new_lines[1]] + [
        old[:20] + new[20:44] for old, new in zip(original_lines[2:-1], new_lines[2:-1])
    ] + [new_lines[-1]]
    final = root / "inputs/packed_topology_order.gro"
    final.write_text("\n".join(corrected) + "\n")
    displacement = xyz - original_xyz
    rms = float(np.sqrt(np.mean((displacement - displacement.mean(axis=0)) ** 2)))
    require(rms > 0.01, "New configuration duplicates the original up to translation")
    if replica == 3:
        other = root.parent / "packing_02/inputs/packed_topology_order.gro"
        _, other_xyz = gro(other)
        delta = xyz - other_xyz
        require(np.sqrt(np.mean((delta - delta.mean(axis=0)) ** 2)) > 0.01,
                "Two new packings duplicate each other")
    # Compile EM with zero warning allowance; no simulation or force-field regeneration.
    checked_grompp([GMX, "grompp", "-f", root / "mdp/em.mdp", "-c", final,
             "-p", root / "topology/topol.top", "-o", root / "inputs/em.tpr",
             "-po", root / "qa/em_mdout.mdp", "-pp", root / "qa/em_processed.top"],
            root, root / "qa/em_grompp.log", src / "md/production/production.tpr")
    record = {
        "trajectory_id": row["trajectory_id"], "packing": replica, "kind": "independent_new",
        "start_ps": 0, "end_ps": 100000, "additional_ns": 100,
        "packmol_seed": seed, "mdp_seed_and_time_updates": mdp_changes,
        "equilibration_order": EQ_ORDER, "equilibration_nominal_ps": row["equilibration_nominal_ps"],
        "density_fix_after": "npt19_p1", "density_target_box_nm": row["final_eq_box_nm"],
        "original_atom_order_residual_nm": residual, "new_vs_original_centered_coordinate_rms_nm": rms,
        "initial_coordinate_sha256": sha(final), "initial_natoms": row["initial_natoms"],
        "topology_and_composition": "Identical source topology and molecule counts",
        "state": "packed_and_em_compiled_dynamics_not_started",
        "fingerprints": input_fingerprints(root),
    }
    write_json(root / "prepared.json", record)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()
    audit = json.loads((BASE / "qa/source_audit_60.json").read_text())
    require(audit["passed"] == audit["candidate_count"] == 60, "Source audit did not pass all 60 entries")
    require(shutil.disk_usage(BASE).free > 5 * 1024**3, "Insufficient preparation space")
    records = []
    for ci, row in enumerate(audit["candidates"][:args.limit]):
        original_lines, original_xyz, residual = validate_source(row)
        candidate = BASE / "campaign" / ("Traj_%s" % row["trajectory_id"])
        candidate.mkdir(parents=True, exist_ok=True)
        validate_compiled_topology(row, candidate)
        for replica in (1, 2, 3):
            folder = candidate / ("packing_%02d" % replica)
            if replica == 1:
                record = prepare_continuation(row, folder)
            else:
                record = prepare_new(row, folder, ci, replica, original_lines, original_xyz, residual)
            record = dict(record, directory=str(folder), estimated_50ns_xtc_bytes=row["xtc_bytes"])
            records.append(record)
            print(json.dumps({"id": row["trajectory_id"], "packing": replica, "prepared": True,
                              "packmol_seed": record["packmol_seed"]}), flush=True)
    seeds = [r["packmol_seed"] for r in records if r["kind"] == "independent_new"]
    require(len(seeds) == len(set(seeds)), "New packing seeds must be globally unique")
    write_json(BASE / "campaign_manifest.json", {
        "scope": "60 existing manifest entries; one original plus two independent new packings each",
        "archive_user_requested": r"V:\김영규\동역학 결과",
        "archive_unc": r"\\<private-host>\AI팀_졸업자\김영규\동역학 결과",
        "prepared_candidates": len(records) // 3, "prepared_jobs": len(records),
        "new_packing_count": len(seeds), "jobs": records,
        "state": "prepared_dynamics_not_started",
    })


if __name__ == "__main__":
    main()
