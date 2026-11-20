#!/usr/bin/env bash
# usage: run_chain_analysis.sh JOB [JOB...]; waits for each run's long analysis to finish first.
set -u
cd ~/research/iscience_extension_300ns_20261113
PY=~/anaconda3/envs/MD/bin/python
for JOB in "$@"; do
  until [ -f "jobs/$JOB/analysis_long/summary.json" ]; do sleep 120; done
  mkdir -p "jobs/$JOB/chain_analysis"
  echo "$(date -Is) start $JOB"
  taskset -c 16-31 nice -n 5 $PY chain_analysis.py "$JOB" > "jobs/$JOB/chain_analysis/run.log" 2>&1 \
    && echo "$(date -Is) done $JOB" || echo "$(date -Is) FAILED $JOB"
done
