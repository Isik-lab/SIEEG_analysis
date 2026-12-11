#!/bin/bash
# Diagnosis Step 2: rescore the paper-code ROI decoding outputs (paper / fixed /
# sign-flip statistics) and compare with touchstone. Submit after the paper-code jobs:
#   sbatch --dependency=afterany:<paper array>:<alpha array> scripts/run_diagnose_roi_paper_diff.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=diag_roi_paper
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/DiagnoseROIPaperDiff/diagnose.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
for d in data/interim/fMRIRegressionPaper data/interim/fMRIRegressionPaperAlpha; do
    n=$(ls $d/sub-*_rois.parquet 2>/dev/null | wc -l)
    echo "$d: $n of 20 participants"
    if [ "$n" -ne 20 ]; then echo "missing outputs in $d; not running"; exit 1; fi
done
/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python scripts/diagnose_roi_paper_diff.py
