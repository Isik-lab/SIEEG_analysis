#!/bin/bash
# ROI onset-latency bootstrap (touchstone): 1,000 bootstrap samples of EEG participants,
# each rerunning the sign-flip cluster test (10,000 flips) for every ROI.
# 20 chunks of 50 samples; task 0 also computes the full sample (-1).
#   sbatch --array=0-19 scripts/run_latency_bootstrap.sbatch
# Then: python scripts/plot_latency.py
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=latency_boot_ts
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim/LatencyBootstrapTS/logs/chunk-%a.out
set -e
cd /orcd/data/ngk/001/users/emaliem/SIEEG_analysis_touchstone
export PYTHONPATH=.:scripts
export CUDA_VISIBLE_DEVICES=
# one thread per allocated CPU: unset, numpy/torch start one per core on the node and
# oversubscribe the 8 allocated CPUs (2-5x slower on busy nodes)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
CHUNK=${CHUNK:-50}
START=$((SLURM_ARRAY_TASK_ID * CHUNK)); STOP=$((START + CHUNK))
[ "$SLURM_ARRAY_TASK_ID" -eq 0 ] && START=-1
ANALYSIS=${ANALYSIS:-roi}   # b2b: ANALYSIS=b2b REG_DIR=data/interim/Back2BackTS_R2 OUT_DIR=data/interim/LatencyBootstrapB2BTS_R2 CHUNK=25 --array=0-39
REG_DIR=${REG_DIR:-data/interim/fMRIRegressionTS}
OUT_DIR=${OUT_DIR:-data/interim/LatencyBootstrapTS}
# all regression outputs must exist (20 ROI files, or 200 back-to-back files)
N_FILES=${N_FILES:-$([ "$ANALYSIS" = b2b ] && echo 200 || echo 20)}
n=$(ls $REG_DIR/sub-*.parquet | wc -l)
[ "$n" -eq "$N_FILES" ] || { echo "expected $N_FILES files in $REG_DIR, found $n"; exit 1; }
$PY scripts/latency_bootstrap.py --analysis $ANALYSIS --reg_dir $REG_DIR --out_dir $OUT_DIR \
    --boot_start $START --boot_stop $STOP
