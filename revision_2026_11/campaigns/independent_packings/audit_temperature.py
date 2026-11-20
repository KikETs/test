"""Read-only production temperature diagnostics for existing 40-50 ns segments."""
import json
import subprocess
import numpy as np
from audit_sources import GMX, fields
from prepare_campaign import BASE, write_json
from pathlib import Path

out = BASE / "qa/source_temperature"
out.mkdir(exist_ok=True)
rows = []
for candidate in json.loads((BASE / "qa/source_audit_60.json").read_text())["candidates"]:
    src = Path(candidate["raw_root"])
    tid = candidate["trajectory_id"]
    xvg = out / ("Traj_%s.xvg" % tid)
    proc = subprocess.run([GMX, "energy", "-f", str(src / "md/production/production.edr"),
                           "-o", str(xvg), "-b", "40000", "-e", "50000"],
                          input="Temperature\n0\n", text=True, capture_output=True, check=True)
    (out / ("Traj_%s.log" % tid)).write_text(proc.stdout + "\n" + proc.stderr)
    a = np.array([[float(v) for v in l.split()] for l in xvg.read_text().splitlines()
                  if l.strip() and not l.startswith(("#", "@"))])
    mdp = fields((src / "mdp/production.mdp").read_text())
    ref = float(mdp["ref-t"])
    y = a[:, 1]
    rows.append({"id": tid, "thermostat": mdp["tcoupl"], "dt_ps": float(mdp["dt"]),
                 "target_K": ref, "mean_K": float(y.mean()), "SD_K": float(y.std(ddof=1)),
                 "min_K": float(y.min()), "max_K": float(y.max()),
                 "mean_relative_offset": float((y.mean() - ref) / ref),
                 "samples": len(y), "interval_ps": [float(a[0, 0]), float(a[-1, 0])]})
write_json(out / "summary.json", rows)
for row in sorted(rows, key=lambda r: abs(r["mean_relative_offset"]), reverse=True)[:10]:
    print(json.dumps(row), flush=True)
