#!/usr/bin/env bash
# Progress of the reference re-run (protocol a build/production and protocol b old-style runs).
W=$HOME/research/iscience_reference_rerun_20261118
cd "$W/runs" || exit 0
echo "runs: $(ls -d Traj_* 2>/dev/null | wc -l)"
for d in Traj_*; do
  l=$(ls -t "$d"/*.log 2>/dev/null | head -1)
  spec=$(grep -ah 'loaded input CSV' "$d"/*.log 2>/dev/null | head -1 | sed 's/.*PSMILES=//' | cut -c1-70)
  st=$(ls "$d/md" 2>/dev/null | tr '\n' ' ' | awk '{print $NF}')
  prod=""; [ -f "$d/md/production/production.log" ] && prod=$(grep -a 'Step' -A1 "$d/md/production/production.log" | tail -1 | awk '{print $2/1000 " ns"}')
  old=""; [ -f "$d/oldstyle/prod_old.log" ] && old=$(grep -a 'Step' -A1 "$d/oldstyle/prod_old.log" | tail -1 | awk '{print $2/1000 " ns"}')
  echo "$d | last=$(basename "$l") | md_stage=$st | prod=$prod | old=$old | $spec"
done
echo "--- build.log tail"; tail -c 400 "$W/build.log" | tr '\r' '\n' | tail -3
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
