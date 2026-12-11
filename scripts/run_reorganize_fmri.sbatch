#!/bin/bash
# Reorganize the fMRI betas of the 4 fMRI participants (McMahon et al., 2023) into
# data/interim/ReorganizefMRI: response_data (reliable voxels x 250 videos), metadata
# (one row per voxel: ROI and stream labels), stimulus_data. Voxels shared by two or
# more localizer ROIs are dropped from every ROI (reorganize_fmri.py).
#   sbatch scripts/run_reorganize_fmri.sbatch
#   FWHM=12 sbatch --export=ALL scripts/run_reorganize_fmri.sbatch   # smoothed betas for the whole brain
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=reorganize_fmri
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/ReorganizefMRI/logs/%x-%j.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis
export PYTHONPATH=.:scripts
/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python scripts/reorganize_fmri.py \
    --data_dir data ${FWHM:+--fwhm $FWHM}
