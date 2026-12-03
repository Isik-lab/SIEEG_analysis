#!/bin/bash
# ROI onset-latency bootstrap (touchstone): 1,000 bootstrap samples of EEG participants,
# each rerunning the sign-flip cluster test (10,000 flips) for every ROI.
# 20 chunks of 50 samples; task 0 also computes the full sample (-1).
#   sbatch --array=0-19 scripts/run_latency_bootstrap.sbatch
# Then: python scripts/plot_latency.py
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=latency_boot_ts
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/LatencyBootstrapTS/logs/chunk-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
CHUNK=50
START=$((SLURM_ARRAY_TASK_ID * CHUNK)); STOP=$((START + CHUNK))
[ "$SLURM_ARRAY_TASK_ID" -eq 0 ] && START=-1
$PY scripts/latency_bootstrap.py --boot_start $START --boot_stop $STOP
