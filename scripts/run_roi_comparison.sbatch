#!/bin/bash
# ROI comparison (manuscript-era code, 6d4e387): EEG -> fMRI ROI decoding with the
# original fracridge ROIs and the revised GLMsingle ROIs, scored with Pearson r and
# R^2. No permutations or bootstraps (--n_perm 0). Revision alpha grid (script
# defaults); R^2 fits choose alpha by LOO squared error (corrected ridge).
#   sbatch --array=1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21 scripts/run_roi_comparison.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=roi_comparison
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/ROIComparison/touchstone/logs/slurm_sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
DATA=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
EEG=$DATA/eegPreprocessing/all_trials/sub-$S.parquet
for ROISET in fracridge glmsingle; do
  if [ $ROISET = fracridge ]; then FMRI=$DATA/ReorganizefMRI; else FMRI=$DATA/ReorganizefMRI_glmsingle; fi
  for SCORE in pearsonr r2_score; do
    OUT=$DATA/ROIComparison/touchstone/${ROISET}_${SCORE}
    [ -f $OUT/sub-${S}_rois.parquet ] && continue
    $PY scripts/fmri_regression.py -e $EEG -f $FMRI -o $OUT --scoring $SCORE --n_perm 0
  done
done
