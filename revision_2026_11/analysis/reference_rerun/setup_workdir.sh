#!/usr/bin/env bash
# Create an isolated work root for the reference re-run. The original project folder is only read.
set -euo pipefail
SRC=/media/user/3d624275-f755-4589-9b15-8ac63a4a58bb/DL/SPE-DESIGN-PIPELINE/MY_PAPER_RELATED/gromacs_eval_pred_conductivity
W=$HOME/research/iscience_reference_rerun_20261118
mkdir -p "$W"
cd "$W"
for f in gromacs_new.ipynb gromacs_new_batch_eval_top_bottom_stratified.ipynb gromacs_new_pipeline_importable.py simulation-trajectory-aggregate.csv; do
  cp -p "$SRC/$f" "$W/$f"
done
for d in batch_utils phase_scripts pysoftk ff_sources source; do
  [ -d "$SRC/$d" ] && cp -rp "$SRC/$d" "$W/$d"
done
cp -rp "$SRC/shared_cache" "$W/shared_cache"
mkdir -p runs results qa
sha256sum gromacs_new.ipynb gromacs_new_pipeline_importable.py simulation-trajectory-aggregate.csv > qa/source_sha256.txt
echo "work root ready: $W"
ls "$W"
du -sh "$W"
