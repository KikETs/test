#!/usr/bin/env bash
# For every job in long_analysis_jobs.tsv (queue order): wait for the final .gro, then run the long-trajectory
# analysis and the Li-chain analysis. Finished steps are skipped, so it can be restarted safely.
# CPU cores 16-31 only (mdrun is pinned to 0-15).
set -u
cd ~/research/iscience_extension_300ns_20261113
PY=~/anaconda3/envs/MD/bin/python
GMX=/usr/local/gromacs/bin/gmx
M='/mnt/iscience_archive/김영규/동역학 결과'
exec 9> auto_analysis.lock; flock -n 9 || { echo "another run_auto_analysis.sh is running"; exit 1; }
while IFS=$'\t' read -r JOB PRIOR; do
  [ -z "$JOB" ] && continue
  D="jobs/$JOB"
  if [ ! -f "$D/analysis_long/summary.json" ]; then
    for f in ion_coordinates_nm.npy cluster_populations.npz rdf_cutoff.json; do
      [ -f "$M/$PRIOR/$f" ] || { echo "$(date -Is) MISSING prior $M/$PRIOR/$f for $JOB"; continue 2; }
    done
    until [ -f "$D/extend.part0002.gro" ]; do sleep 120; done
    echo "$(date -Is) long start $JOB"; mkdir -p "$D/analysis_long"
    printf 'Temperature\nPotential\nPressure\n0\n' | $GMX energy -f "$D/extend.part0002.edr" \
        -o "$D/analysis_long/thermo_ext.xvg" -xvg none > "$D/analysis_long/energy.log" 2>&1
    if taskset -c 16-31 nice -n 5 $PY ext_analysis.py "$JOB" "$M/$PRIOR" < /dev/null > "$D/analysis_long/run.log" 2>&1; then
      echo "$(date -Is) long done $JOB"; else echo "$(date -Is) long FAILED $JOB"; continue; fi
  fi
  if [ ! -f "$D/chain_analysis/summary.json" ]; then
    echo "$(date -Is) chain start $JOB"; mkdir -p "$D/chain_analysis"
    if taskset -c 16-31 nice -n 5 $PY chain_analysis.py "$JOB" < /dev/null > "$D/chain_analysis/run.log" 2>&1; then
      echo "$(date -Is) chain done $JOB"; else echo "$(date -Is) chain FAILED $JOB"; fi
  fi
done < long_analysis_jobs.tsv
echo "$(date -Is) all listed jobs processed"
