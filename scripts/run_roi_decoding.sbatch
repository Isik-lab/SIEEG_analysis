#!/bin/bash
# ROI decoding (touchstone): original (fracridge) ROIs, Pearson r, deepjuice ridge
# (alpha by leave-one-out Pearson, logspace(-1, 7, 33)), refit permutation null
# with 1,000 shuffles of the training fMRI (its mean = each participant's chance).
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_roi_decoding.sbatch
# R^2 (alpha by LOO squared error, ridge_gcv_batched): add SCORING=r2_score OUT=data/interim/fMRIRegressionTS_R2
# Then: python scripts/plot_roi_decoding.py --overwrite -r data/interim/fMRIRegressionTS -o data/interim/PlotROIDecodingTS
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=roi_decoding_ts
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/fMRIRegressionTS/logs/sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=  # CPU only: the same numerics on every node
# one thread per allocated CPU: unset, numpy/torch start one per core on the node and
# oversubscribe the 8 allocated CPUs (2-5x slower on busy nodes)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
FMRI=${FMRI:-data/interim/ReorganizefMRI}      # override: FMRI=... OUT=... ROIS="MT EBA" sbatch --export=ALL ...
OUT=${OUT:-data/interim/fMRIRegressionTS}
SCORING=${SCORING:-pearsonr}                   # R^2: SCORING=r2_score OUT=data/interim/fMRIRegressionTS_R2
$PY scripts/fmri_regression.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f $FMRI -o $OUT --scoring $SCORING --n_perm 1000 ${ROIS:+--rois $ROIS}
