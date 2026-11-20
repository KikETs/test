#!/usr/bin/env bash
W=$HOME/research/iscience_reference_rerun_20261118
echo "== processes"
ps -eo pid,ppid,etime,pcpu,args | grep -E 'gmx|acpype|antechamber|packmol|run_build|run_oldstyle|phase_|python.*reference_rerun|equilib' | grep -v grep | cut -c1-220
echo "== gpu"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo "== files in work root (newest)"
ls -lt --time-style=+%H:%M "$W" | head -15
echo "== build.log lines mentioning Waiting/Starting"
grep -an 'Waiting for original\|Starting equilibration\|already prepared' "$W"/*.log 2>/dev/null | head
echo "== 27710 md tail"
tail -5 "$W/runs/Traj_27710/md_attempt1.log" 2>/dev/null
ls -lt --time-style=+%H:%M "$W/runs/Traj_27710/md" | head -5
