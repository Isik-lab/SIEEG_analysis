#!/bin/bash
# Back-to-back regression (touchstone): original (fracridge) ROIs, Pearson r, deepjuice
# ridge in both stages (alpha by leave-one-out Pearson, logspace(-1, 7, 33)), refit
# permutation null of stage 2 with 1,000 shuffles (its mean = each participant's chance).
# One feature per job array:
#   for F in alexnet moten expanse object agent_distance facingness joint_action communication valence arousal; do
#     FEATURE=$F sbatch --export=ALL --job-name=b2b_$F --array=1-6,8-21 scripts/run_back_to_back.sbatch; done
# Then: python scripts/plot_back2back.py --overwrite -i data/interim/Back2BackTS -o data/interim/PlotBack2BackTS
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/Back2BackTS/logs/%x-sub-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=  # CPU only: the same numerics on every node
# one thread per allocated CPU: unset, numpy/torch start one per core on the node and
# oversubscribe the 8 allocated CPUs (2-5x slower on busy nodes)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
S=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
: "${FEATURE:?set FEATURE}"
SCORING=${SCORING:-pearsonr}       # R^2: SCORING=r2_score OUT=data/interim/Back2BackTS_R2
OUT=${OUT:-data/interim/Back2BackTS}
$PY scripts/back_to_back.py -e data/interim/eegPreprocessing/all_trials/sub-$S.parquet \
    -f data/interim/ReorganizefMRI -o $OUT \
    -a data/interim/AlexNetActivations/alexnet_conv2.npy \
    -m data/interim/MotionEnergyActivations/motion_energy.npy \
    -x "[\"$FEATURE\"]" --n_perm 1000 --scoring $SCORING
