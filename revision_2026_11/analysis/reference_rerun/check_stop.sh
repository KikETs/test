#!/usr/bin/env bash
cd ~/research/iscience_reference_rerun_20261118
for f in gromacs_new.ipynb gromacs_new_pipeline_importable.py phase_scripts/gromacs_new_phase_md.py; do
  printf '%s: ' "$f"; grep -c 'GROMACS_MD_STOP_AFTER_STAGE' "$f"
done
grep -n 'GROMACS_MD_STOP_AFTER_STAGE' phase_scripts/gromacs_new_phase_md.py gromacs_new_pipeline_importable.py | head -5
grep -n 'def run_production\|PRODUCTION_REPLICAS\|def main' phase_scripts/gromacs_new_phase_md.py | head -10
