#!/bin/bash
# Average the voxelwise predictions over EEG participants and save NIfTI maps
# (fmri_whole_brain.py). Submit after run_whole_brain.sbatch:
#   sbatch --dependency=afterok:<array id> scripts/run_whole_brain_average.sbatch
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=whole_brain_avg
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/fMRIWholeBrain/logs/average.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
n=$(ls data/interim/fMRIRegressionWholeBrain/sub-*_full-brain_time-479.parquet | wc -l)
[ "$n" -eq 20 ] || { echo "expected 20 participants, found $n"; exit 1; }
/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python scripts/fmri_whole_brain.py --top_dir .
