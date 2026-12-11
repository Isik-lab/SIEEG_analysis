#!/bin/bash
# Chance level (refit null, 20 perms, 2,500 voxels per fMRI participant) for the voxelwise weight ED (R1 rec. 11),
# one EEG participant per task.
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_voxel_beta_dimensionality_null.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=vox_ed_null
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone/data/interim/EEGDimensionality/logs/null-sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
$PY scripts/voxel_beta_dimensionality_null.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f data/interim/ReorganizefMRI -o data/interim/EEGDimensionality
