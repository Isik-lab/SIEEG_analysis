#!/bin/bash
# Weights and activation patterns of the touchstone ROI decoding (same fit as
# run_roi_decoding.sbatch, without the permutations), one EEG participant per task.
#   mkdir -p data/interim/ROIBetasTS/logs
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_roi_betas.sbatch
# Then: python scripts/plot_roi_betas_topo.py
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=roi_betas_ts
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/ROIBetasTS/logs/sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=  # CPU only, as the decoding fit
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
$PY scripts/roi_betas.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f data/interim/ReorganizefMRI -o data/interim/ROIBetasTS
