#!/bin/bash
# Pre-specified onset-latency comparisons by label-swap permutation (10,000 permutations,
# each rerunning the sign-flip cluster test, 10,000 flips, on both pseudo-cells).
# One task = one comparison x one chunk of CHUNK permutations; task id = pair * N_CHUNK + chunk.
#   back-to-back (4 pairs):  ANALYSIS=b2b sbatch --array=0-39 scripts/run_latency_permutation.sbatch
#   ROI decoding (5 pairs):  ANALYSIS=roi sbatch --array=0-49 scripts/run_latency_permutation.sbatch
# Without peak normalization: EXTRA="--no-normalize --out_dir data/interim/LatencyPermutationB2B_nonorm"
# Then: python scripts/latency_permutation.py --analysis {b2b,roi} --pairs scripts/latency_pairs_{b2b,roi}.txt --summarize
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=latency_perm
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/LatencyPermutation_logs/%x-%A_%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
ANALYSIS=${ANALYSIS:?set ANALYSIS=b2b or roi}
N_PERM=${N_PERM:-10000}
N_CHUNK=${N_CHUNK:-10}
CHUNK=$((N_PERM / N_CHUNK))
PAIR=$((SLURM_ARRAY_TASK_ID / N_CHUNK))
START=$(( (SLURM_ARRAY_TASK_ID % N_CHUNK) * CHUNK )); STOP=$((START + CHUNK))
$PY scripts/latency_permutation.py --analysis $ANALYSIS --pairs scripts/latency_pairs_$ANALYSIS.txt \
    --index $PAIR --perm_start $START --perm_stop $STOP $EXTRA
