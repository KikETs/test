"""One bounded MD job at a time. Archive acknowledgment gates trajectory cleanup.

No automatic recovery from a failed simulation, no original-file writes, no
simulation deletion before a matching archive receipt has been verified.
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from audit_sources import GMX, dump, fields, sha, single_float
from prepare_campaign import (
    BASE, EQ_ORDER, checked_grompp, command, gro, require, topology_section,
    verify_prepared, write_json,
)


from uniform_support import validate_tpr, verify_assignment, energy_gate
NODE_CONFIG = json.loads((BASE / "node_config.json").read_text())
THREADS = str(NODE_CONFIG["omp_threads"])
# Validated GPU placement for production and 50-100 ns continuation only.
PRODUCTION_GPU_OFFLOAD = True

def now():
    return datetime.now(timezone.utc).isoformat()


def job_root(tid, packing):
    root = BASE / "campaign" / ("Traj_%d" % tid) / ("packing_%02d" % packing)
    require(root.resolve().parent.parent == (BASE / "campaign").resolve(), "Invalid job path")
    require(packing in (1, 2, 3), "Invalid packing")
    return root


def state(root, value, **kwargs):
    data = {"state": value, "updated_utc": now(), **kwargs}
    write_json(root / "status.json", data)
    return data


def check_log(path):
    text = path.read_text(errors="replace")
    require(not re.search(r"LINCS WARNING|constraint failure|Fatal error:|Segmentation fault",
                          text, re.I), "Dynamics requires inspection: " + str(path))


def run_mdrun(root, folder, stage, tpr, checkpoint=None, em=False):
    require(not (folder / "mdrun.log").exists(), "Partial MD output exists; explicit recovery required")
    offload = "gpu" if PRODUCTION_GPU_OFFLOAD and stage in {"production", "continuation"} and not em else "cpu"
    cmd = [GMX, "mdrun", "-s", str(tpr), "-deffnm", stage, "-ntmpi", "1", "-ntomp", THREADS,
           "-pin", "on", "-cpt", "5", "-nb", "cpu" if em else "gpu",
           "-pme", "cpu" if em else "gpu", "-bonded", offload, "-update", offload]
    if not em:
        cmd += ["-gpu_id", "0"]
    if checkpoint is not None:
        require(checkpoint.is_file() and checkpoint.stat().st_size > 0, "Missing restart checkpoint")
        require(single_float(dump("-cp", checkpoint), "t") == 50000, "Continuation must start at 50 ns")
        cmd += ["-cpi", str(checkpoint), "-noappend"]
    state(root, "running", worker_pid=os.getpid(), stage=stage, command=cmd)
    with (folder / "mdrun.log").open("w") as out:
        proc = subprocess.Popen(cmd, cwd=folder, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, "OMP_NUM_THREADS": THREADS})
        state(root, "running", worker_pid=os.getpid(), mdrun_pid=proc.pid, stage=stage, command=cmd)
        rc = proc.wait()
    require(rc == 0, "mdrun failed in " + str(folder))
    check_log(folder / "mdrun.log")
    for p in folder.glob(stage + "*.log"):
        check_log(p)
    outputs = list(folder.glob(stage + "*.gro"))
    require(len(outputs) == 1, "Expected one final structure")
    gro(outputs[0])
    return outputs[0]


def compile_stage(root, stage, coordinates, prev_checkpoint=None):
    folder = root / "md" / stage
    require(not folder.exists(), "Existing stage directory requires explicit review: " + str(folder))
    folder.mkdir(parents=True)
    mdp = root / "mdp" / (("em" if stage == "em2" else stage) + ".mdp")
    f = fields(mdp.read_text())
    args = [GMX, "grompp", "-f", mdp, "-c", coordinates, "-p", root / "topology/topol.top",
            "-o", folder / (stage + ".tpr"), "-po", folder / "mdout.mdp",
            "-pp", folder / "processed.top"]
    if "POSRES" in f.get("define", ""):
        args += ["-r", coordinates]
    if prev_checkpoint is not None:
        require(prev_checkpoint.is_file(), "Missing preceding-stage checkpoint")
        args += ["-t", prev_checkpoint]
    tid = json.loads((root / "prepared.json").read_text())["trajectory_id"]
    original = Path(json.loads((BASE / "qa/source_audit_60.json").read_text())["candidates"][0]["raw_root"]).parent
    source_stage = "production" if stage == "reeq" else ("em" if stage == "em2" else stage)
    source_tpr = original / ("Traj_%s" % tid) / "md" / source_stage / (source_stage + ".tpr")
    require(source_tpr.is_file(), "Original stage TPR unavailable")
    checked_grompp(args, folder, folder / "grompp.log", source_tpr)
    tpr = folder / (stage + ".tpr")
    td = dump("-s", tpr)
    if stage in ("production", "reeq"):
        validate_tpr(tpr, 100000 if stage == "production" else 2000)
    if stage == "production":
        require(single_float(td, "tinit") == single_float(td, "init-step") == 0, "Production clock not zero")
        require(single_float(td, "nsteps") * single_float(td, "dt") == 100000, "Production duration not 100 ns")
        require(topology_section(td) == topology_section(dump("-s", source_tpr)),
                "New production topology differs from retained trajectory")
        write_json(folder / "production_start_validation.json", {
            "start_ps": 0, "end_ps": 100000, "new_velocities": False,
            "equilibration_checkpoint": str(prev_checkpoint), "topology_matches_original": True,
            "tpr_sha256": sha(tpr),
        })
    return folder, tpr


def finish_stage(folder, stage, expected_ps=None):
    if expected_ps is not None:
        cp = folder / (stage + ".cpt")
        require(cp.is_file(), "Missing completed-stage checkpoint")
        final_time = single_float(dump("-cp", cp), "t")
        require(abs(final_time - expected_ps) < 1e-5, "Stage ended at wrong time: %s" % final_time)
    else:
        logs = "\n".join(p.read_text(errors="replace") for p in folder.glob("*.log"))
        require(re.search(r"converged to Fmax", logs) is not None,
                "Energy minimization convergence requires inspection")


def equilibrium_checks(root, record):
    folder = root / "md/nvt2"
    out = root / "qa/equilibration_tail.xvg"
    proc = subprocess.run([GMX, "energy", "-f", str(folder / "nvt2.edr"), "-o", str(out), "-b", "400"],
                          input="Temperature\nPotential\n0\n", text=True, capture_output=True, timeout=120)
    (root / "qa/equilibration_energy.log").write_text(proc.stdout + "\n" + proc.stderr)
    require(proc.returncode == 0, "Cannot extract equilibration diagnostics")
    text = out.read_text()
    legends = {int(i): name for i, name in re.findall(r'@ s(\d+) legend "([^"]+)"', text)}
    data = np.array([[float(v) for v in l.split()] for l in text.splitlines()
                     if l.strip() and not l.startswith(("#", "@"))])
    require(len(data) >= 10 and np.isfinite(data).all(), "Insufficient equilibration diagnostic data")
    temp = data[:, 1 + next(i for i, n in legends.items() if n == "Temperature")]
    pot = data[:, 1 + next(i for i, n in legends.items() if n == "Potential")]
    ref = float(fields((root / "mdp/nvt2.mdp").read_text())["ref-t"])
    split = len(data) // 2
    temp_diff = abs(float(temp[:split].mean() - temp[split:].mean()))
    potential_shift = abs(float(pot[:split].mean() - pot[split:].mean())) / record["initial_natoms"]
    report = {
        "tail_interval_ps": [float(data[0, 0]), float(data[-1, 0])], "temperature_mean_K": float(temp.mean()),
        "temperature_target_K": ref, "temperature_half_block_difference_K": temp_diff,
        "potential_half_block_shift_kJ_mol_per_atom": potential_shift,
        "criteria": {"temperature_mean_relative_error_max": 0.05, "temperature_block_difference_relative_max": 0.03,
                     "potential_block_shift_per_atom_max_kJ_mol": 0.5},
        "scope": "Preparation stability checks; long-time transport convergence is assessed from production.",
    }
    passed = abs(temp.mean() - ref) <= 0.05 * ref and temp_diff <= 0.03 * ref and potential_shift <= 0.5
    report["pass"] = bool(passed)
    write_json(root / "qa/equilibration_tail_validation.json", report)
    require(passed, "Equilibration requires review before production")


def run_new(root, record):
    coords = root / "inputs/packed_topology_order.gro"
    folder, tpr = compile_stage(root, "em", coords)
    coords = run_mdrun(root, folder, "em", tpr, em=True)
    finish_stage(folder, "em")
    previous = None
    for stage in EQ_ORDER:
        folder, tpr = compile_stage(root, stage, coords, previous)
        coords = run_mdrun(root, folder, stage, tpr)
        f = fields((root / "mdp" / (stage + ".mdp")).read_text())
        finish_stage(folder, stage, float(f["dt"]) * int(f["nsteps"]))
        previous = folder / (stage + ".cpt")
        if stage == "npt19_p1":
            dens = root / "md/densfix"
            dens.mkdir()
            lines, _ = gro(coords)
            box = [float(x) for x in lines[-1].split()]
            target = record["density_target_box_nm"]
            require(len(box) == len(target) == 3 and max(target) - min(target) < 1e-5,
                    "Unexpected density target box")
            scale = target[0] / (box[0] * box[1] * box[2]) ** (1 / 3)
            require(0.5 < scale < 2.0, "Large density correction requires review")
            scaled = dens / "densfix.gro"
            command([GMX, "editconf", "-f", coords, "-o", scaled, "-scale"] + ["%.8f" % scale] * 3,
                    dens, dens / "editconf.log")
            write_json(dens / "density_adjustment.json", {"target_box_nm": target, "previous_box_nm": box, "scale": scale})
            folder, tpr = compile_stage(root, "em2", scaled)
            coords = run_mdrun(root, folder, "em2", tpr, em=True)
            finish_stage(folder, "em2")
            previous = None
    equilibrium_checks(root, record)
    folder, tpr = compile_stage(root, "production", coords, previous)
    run_mdrun(root, folder, "production", tpr)
    finish_stage(folder, "production", 100000)


def check_xtc(path, expected_start, expected_end, log):
    output = command([GMX, "check", "-f", path], path.parent, log)
    # gmx check does not always print the final timestamp. Read the actual first/last frames.
    # The low-level XDR reader keeps its offsets in memory and does not write into the source folder.
    with XTCFile(str(path), "r") as trajectory:
        count = len(trajectory)
        require(count > 1, "Trajectory has fewer than two frames")
        first = trajectory.read()
        trajectory.seek(count - 1)
        last = trajectory.read()
    require(abs(float(first.time) - expected_start) < 0.01 and
            abs(float(last.time) - expected_end) < 0.01,
            "Trajectory time bounds differ from protocol")
    require("WARNING" not in output and "not match" not in output, "Trajectory integrity requires review")
    write_json(log.with_suffix(".json"), {
        "frames": count, "first_time_ps": float(first.time), "last_time_ps": float(last.time),
        "first_step": int(first.step), "last_step": int(last.step), "pass": True,
    })


def make_archive_manifest(root, record):
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("status.json", "archive_manifest.json", "archive_receipt.json"):
            continue
        require(not p.is_symlink(), "Archive file must not be a symlink")
        entries.append({"source": str(p), "relative": str(p.relative_to(root)), "bytes": p.stat().st_size,
                        "sha256": sha(p), "cleanup_allowed":
                        str(p.relative_to(root)).startswith("md/") and p.suffix in (".xtc", ".trr")})
    if record["kind"] == "continuation":
        src = Path(record["original_0_50ns"])
        for ext in ("xtc", "edr", "log", "tpr", "cpt"):
            p = src / ("production." + ext)
            entries.append({"source": str(p), "relative": "original_0_50ns/" + p.name,
                            "bytes": p.stat().st_size, "sha256": sha(p), "cleanup_allowed": False})
    result = {"trajectory_id": record["trajectory_id"], "packing": record["packing"],
              "created_utc": now(), "files": entries,
              "time_layout": "Keep original 0-50 ns plus extension 50-100 ns with boundary-frame deduplication"
              if record["kind"] == "continuation" else ("Retained original packing, common-protocol re-equilibration, new production 0-100 ns" if record["kind"] == "reconditioned_original" else "New independent packing, production 0-100 ns"),
              "protocol_id": record["protocol_id"], "assigned_host": NODE_CONFIG["host_id"],
              "campaign_manifest_sha256": sha(BASE / "campaign_manifest.json")}
    write_json(root / "archive_manifest.json", result)
    state(root, "awaiting_archive", archive_manifest_sha256=sha(root / "archive_manifest.json"),
          final_production_time_ps=100000)


def run_reconditioned(root, record):
    folder, tpr = compile_stage(root, "reeq", root / "inputs/original_50ns.gro", root / "inputs/original_50ns.cpt")
    coords = run_mdrun(root, folder, "reeq", tpr)
    finish_stage(folder, "reeq", 2000)
    energy_gate(folder, "reeq", record["initial_natoms"], 1000)
    folder, tpr = compile_stage(root, "production", coords, folder / "reeq.cpt")
    run_mdrun(root, folder, "production", tpr)
    finish_stage(folder, "production", 100000)


def run_job(tid, packing):
    root = job_root(tid, packing)
    manifest_path = BASE / "campaign_manifest.json"
    valid = json.loads((BASE / "qa/preparation_validation.json").read_text())
    require(valid["passed"] and valid["manifest_sha256"] == sha(manifest_path), "Preparation validation missing/stale")
    manifest = json.loads(manifest_path.read_text())
    match = [x for x in manifest["jobs"] if x["trajectory_id"] == tid and x["packing"] == packing]
    require(len(match) == 1, "Job not in frozen manifest")
    job = match[0]
    verify_assignment(job)
    record = verify_prepared(root)
    require(sha(root / "prepared.json") == job["prepared_sha256"] and record["fingerprints"] == job["fingerprints"], "Prepared record differs from frozen manifest")
    require(not (root / "status.json").exists(), "Existing job status requires review")
    needed = job["estimated_50ns_xtc_bytes"] * (1.5 if record["kind"] == "continuation" else 3.0) + 20 * 1024**3
    require(shutil.disk_usage(BASE).free > needed, "Insufficient bounded job workspace")
    with (BASE / "gpu_worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state(root, "starting", worker_pid=os.getpid(), requested_start_ps=record["start_ps"])
        try:
            if record["kind"] == "continuation":
                validate_tpr(root / "inputs/continuation_until_100ns.tpr", 100000)
                src = Path(record["original_0_50ns"])
                require(sha(src / "production.tpr") == record["source_tpr_sha256"] and
                        sha(src / "production.cpt") == record["source_cpt_sha256"], "Original restart source changed")
                check_xtc(src / "production.xtc", 0, 50000, root / "qa/original_xtc_check.log")
                folder = root / "md/continuation"
                folder.mkdir(parents=True)
                run_mdrun(root, folder, "continuation", root / "inputs/continuation_until_100ns.tpr",
                          root / "inputs/original_50ns.cpt")
                finish_stage(folder, "continuation", 100000)
                xtcs = list(folder.glob("continuation*.xtc"))
                require(len(xtcs) == 1, "Expected one new trajectory segment")
                check_xtc(xtcs[0], 50000, 100000, root / "qa/extension_xtc_check.log")
            elif record["kind"] == "reconditioned_original":
                run_reconditioned(root, record)
                check_xtc(root / "md/production/production.xtc", 0, 100000, root / "qa/production_xtc_check.log")
            else:
                run_new(root, record)
                check_xtc(root / "md/production/production.xtc", 0, 100000, root / "qa/production_xtc_check.log")
            make_archive_manifest(root, record)
        except BaseException as exc:
            state(root, "failed_requires_review", worker_pid=os.getpid(),
                  error=type(exc).__name__ + ": " + str(exc), traceback=traceback.format_exc())
            raise


def archive_ack(tid, packing):
    root = job_root(tid, packing)
    status = json.loads((root / "status.json").read_text())
    require(status["state"] == "awaiting_archive", "Job is not awaiting archival")
    receipt = json.loads((root / "archive_receipt.json").read_text())
    require(receipt["verified"] is True and
            receipt["archive_manifest_sha256"] == sha(root / "archive_manifest.json") and
            receipt["trajectory_id"] == tid and receipt["packing"] == packing,
            "Archive receipt does not match this job")
    manifest = json.loads((root / "archive_manifest.json").read_text())
    require(receipt["files_verified"] == len(manifest["files"]), "Incomplete archive receipt")
    # A two-pass check avoids any cleanup if a single file differs from the archived manifest.
    cleanup = []
    for item in manifest["files"]:
        if item["cleanup_allowed"]:
            p = Path(item["source"])
            require(root / "md" in p.resolve().parents and p.is_file() and not p.is_symlink(),
                    "Cleanup target escaped this newly created job")
            require(p.suffix in (".xtc", ".trr"), "Only verified new coordinate trajectories may be cleaned")
            require(p.stat().st_size == item["bytes"] and sha(p) == item["sha256"],
                    "File changed since archival")
            cleanup.append(p)
    for p in cleanup:
        p.unlink()
    state(root, "archived", archive_directory=receipt["archive_directory"],
          archive_manifest_sha256=receipt["archive_manifest_sha256"], files_verified=receipt["files_verified"],
          final_production_time_ps=100000, removed_server_output_files=len(cleanup))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "start", "status", "archive-ack"])
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--packing", type=int, required=True)
    args = parser.parse_args()
    root = job_root(args.id, args.packing)
    if args.action == "status":
        print((root / "status.json").read_text() if (root / "status.json").exists() else '{"state":"prepared"}')
    elif args.action == "archive-ack":
        archive_ack(args.id, args.packing)
        print((root / "status.json").read_text())
    elif args.action == "start":
        jobs = json.loads((BASE / "campaign_manifest.json").read_text())["jobs"]
        matches = [j for j in jobs if j["trajectory_id"] == args.id and j["packing"] == args.packing]
        require(len(matches) == 1, "Job absent from manifest")
        verify_assignment(matches[0])
        require(sha(root / "prepared.json") == matches[0]["prepared_sha256"], "Prepared record changed")
        verify_prepared(root)
        require(not (root / "status.json").exists(), "Job has already been started")
        with (root / "worker.log").open("x") as out:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run",
                                        "--id", str(args.id), "--packing", str(args.packing)],
                                       stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                       start_new_session=True, cwd=BASE)
        print(json.dumps({"worker_pid": process.pid}))
    else:
        run_job(args.id, args.packing)


if __name__ == "__main__":
    main()
