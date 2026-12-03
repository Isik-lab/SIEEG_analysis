#!/bin/bash
# Run the ROI comparison locally: 20 EEG participants x {fracridge, glmsingle} ROIs
# x {pearsonr, r2_score}, no permutations, revision alpha grid (script defaults).
# Two runs at a time; skips outputs that exist.
#   bash scripts/run_roi_comparison_local.sh
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
export DATA=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim
export OUT=$DATA/ROIComparison/touchstone
mkdir -p $OUT/logs
run() {
  S=$1; ROISET=$2; SCORE=$3
  if [ $ROISET = fracridge ]; then FMRI=$DATA/ReorganizefMRI; else FMRI=$DATA/ReorganizefMRI_glmsingle; fi
  [ -f $OUT/${ROISET}_${SCORE}/sub-${S}_rois.parquet ] && return 0
  $PY scripts/fmri_regression.py -e $DATA/eegPreprocessing/all_trials/sub-$S.parquet -f $FMRI \
    -o $OUT/${ROISET}_${SCORE} --scoring $SCORE --n_perm 0 > $OUT/logs/sub-${S}_${ROISET}_${SCORE}.log 2>&1 \
    && echo "done sub-$S $ROISET $SCORE" || echo "FAILED sub-$S $ROISET $SCORE"
}
export -f run
for s in 01 02 03 04 05 06 08 09 10 11 12 13 14 15 16 17 18 19 20 21; do
  for r in fracridge glmsingle; do for c in pearsonr r2_score; do echo "$s $r $c"; done; done
done | xargs -P 2 -L 1 bash -c 'run $0 $1 $2'
echo ALL FINISHED
