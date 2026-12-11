#!/bin/bash
# Whole-brain voxelwise prediction (touchstone): smoothed voxelwise betas (12 mm FWHM),
# deepjuice ridge with alpha by leave-one-out Pearson over logspace(-1, 7, 33), no PCA,
# Pearson r per voxel in the test set. No permutation null (as in the paper's
# whole-brain figure). One task per EEG participant; writes one file per time point.
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_whole_brain.sbatch
# Then (average over EEG participants, NIfTI per fMRI participant and time point):
#   sbatch scripts/run_whole_brain_average.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=whole_brain
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/fMRIRegressionWholeBrain/logs/sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=  # CPU only: the same numerics on every node
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
OUT=${OUT:-data/interim/fMRIRegressionWholeBrain}
$PY scripts/fmri_regression.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f data/interim/ReorganizefMRI -o $OUT --no-roi_mean --smoothing
