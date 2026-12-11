#!/bin/bash
# EEG split-half reliability (100 random split halves of each video's repetitions,
# Spearman-Brown corrected), one EEG participant per task.
#   SPLIT=test  (default) test set: 50 videos x 16 repetitions
#   SPLIT=train training set: 200 videos x 4 repetitions, with --drop_unsplittable
#               (videos left with a single trial after preprocessing cannot be split)
#   SPLIT=train sbatch --export=ALL scripts/run_eeg_reliability.sbatch
# Then: python scripts/plot_reliability.py --overwrite; python scripts/plot_reliability_topo.py
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=eeg_reliability
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/eegReliability/logs/sub-%a_%x.out
#SBATCH --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21
#SBATCH --requeue
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
SPLIT=${SPLIT:-test}
EXTRA=$([ "$SPLIT" = train ] && echo --drop_unsplittable || true)
$PY scripts/eeg_reliability.py -s $SLURM_ARRAY_TASK_ID -d $SPLIT --n_splits 100 $EXTRA \
  -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet -o data/interim/eegReliability
