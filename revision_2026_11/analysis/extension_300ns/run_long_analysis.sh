#!/usr/bin/env bash
# Sequential long-trajectory analysis; waits for each run's final .gro. CPU cores 16-31 (mdrun is pinned to 0-15).
set -u
cd ~/research/iscience_extension_300ns_20261113
PY=~/anaconda3/envs/MD/bin/python
GMX=/usr/local/gromacs/bin/gmx
M='/mnt/iscience_archive/김영규/동역학 결과'
while IFS=$'\t' read -r JOB PRIOR; do
  [ -z "$JOB" ] && continue
  [ -f "jobs/$JOB/analysis_long/summary.json" ] && { echo "$(date -Is) skip $JOB (done)"; continue; }
  until [ -f "jobs/$JOB/extend.part0002.gro" ]; do sleep 120; done
  echo "$(date -Is) start $JOB"
  mkdir -p "jobs/$JOB/analysis_long"
  printf 'Temperature\nPotential\nPressure\n0\n' | $GMX energy -f "jobs/$JOB/extend.part0002.edr" \
      -o "jobs/$JOB/analysis_long/thermo_ext.xvg" -xvg none > "jobs/$JOB/analysis_long/energy.log" 2>&1
  taskset -c 16-31 nice -n 5 $PY ext_analysis.py "$JOB" "$M/$PRIOR" > "jobs/$JOB/analysis_long/run.log" 2>&1 \
      && echo "$(date -Is) done $JOB" || echo "$(date -Is) FAILED $JOB (see jobs/$JOB/analysis_long/run.log)"
done < long_analysis_jobs.tsv
