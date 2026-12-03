#!/bin/bash
# ROI comparison (manuscript-era code, 6d4e387): EEG -> fMRI ROI decoding with the
# original fracridge ROIs and the revised GLMsingle ROIs, scored with Pearson r and
# R^2. No permutations or bootstraps. Revision alpha grid (logspace(-1, 7, 33));
# R^2 fits choose alpha by LOO squared error (corrected ridge). One task per EEG
# participant runs all four (scripts/roi_comparison.py).
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_roi_comparison.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=roi_comparison
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/ROIComparison/touchstone/logs/slurm_sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=  # CPU only: the same numerics on every node
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
DATA=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
$PY scripts/roi_comparison.py -e $DATA/eegPreprocessing/all_trials/sub-$S.parquet -o $DATA/ROIComparison/touchstone
