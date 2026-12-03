#!/bin/bash
# EEG split-half reliability on the training set (200 videos x 4 repetitions);
# same invocation as the test-set run, only -d train, plus --drop_unsplittable
# (videos left with a single trial after preprocessing cannot be split).
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=eeg_reliability_train
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/eegReliability/logs/sub-%a_set-train.out
#SBATCH --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21
#SBATCH --requeue
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
$PY scripts/eeg_reliability.py -s $SLURM_ARRAY_TASK_ID -d train --n_splits 100 --drop_unsplittable \
  -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet -o data/interim/eegReliability
