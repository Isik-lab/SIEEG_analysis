#!/bin/bash
# PCA dimensionality of the training-set EEG (response to reviewers, R1 rec. 11),
# one EEG participant per task.
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_eeg_dimensionality.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=eeg_dim
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone/data/interim/EEGDimensionality/logs/sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
$PY scripts/eeg_dimensionality.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f data/interim/ReorganizefMRI -o data/interim/EEGDimensionality
