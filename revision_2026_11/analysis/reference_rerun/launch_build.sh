#!/usr/bin/env bash
# Launch protocol (a) build + production in the background, detached from the SSH session.
set -euo pipefail
W=$HOME/research/iscience_reference_rerun_20261118
cd "$W"
# remove only the empty runs created by the failed first attempt (no MD outputs exist yet)
if [ -d runs ] && ! find runs -name '*.tpr' -o -name '*.xtc' | grep -q .; then rm -rf runs; mkdir runs; fi
export PATH=$HOME/anaconda3/envs/MD/bin:/usr/local/gromacs/bin:$PATH
export GROMACS_INPUT_CSV=$W/results/reference_rerun_manifest_26.csv
export GMX=/usr/local/gromacs/bin/gmx
setsid nohup "$HOME/anaconda3/envs/MD/bin/python" run_build.py > build.log 2>&1 < /dev/null &
echo "launched pid $!"
