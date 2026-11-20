#!/bin/bash -l
# Submit the cue-swap run (tasks_cue_swap, 10 tasks, 14,707 items) for the three
# open-weight models whose weights were cached on Hive on 2026-11-28. Run on Hive.
# One Blackwell per model. Usage: cue_swap_20261128_submit.sh [extra sbatch args]
# Prints "model_key<TAB>job_id" per model.
set -euo pipefail
S=/nfs/hive/scratch/$USER
P=$S/polsci-cueswap-20261128
RUN_ROOT=$P/output/sidecar/cue_swap_20261128
PARTITION=${PARTITION:-high}
cd "$P"
mkdir -p logs
for MODEL_KEY in qwen3_6_27b_fp8 gemma4_31b_it_qat_w4a16 nemotron3_5_lightning_fp8; do
  JOB=$(sbatch --parsable --account=publicgrp --partition=$PARTITION --nodes=1 --gpus=6000_blackwell:1 \
    --cpus-per-task=2 --mem=96G --time=02:00:00 \
    --job-name="cueswap-${MODEL_KEY:0:16}" --output="$P/logs/%x_%j.log" "$@" \
    --export=ALL,MODEL_KEY=$MODEL_KEY,PROJECT_ROOT=$P,RUN_ROOT=$RUN_ROOT,OFFLINE_INSTALL=0,CONFIG_PATH=$P/experiments/cue_swap_20261128.yaml,BAKEOFF_RUNTIME_LOCK=$S/polsci-bakeoff-vllm-0.26.0-py312-cuda130-matched-v2.freeze.txt,CUDA_TOOLKIT_META_VERSION=13.0.2,VLLM_CACHE_ROOT=$S/vllm-cache-nov,XDG_CACHE_HOME=$S/xdg-cache-nov,TRITON_CACHE_DIR=$S/triton-cache-nov \
    experiments/hive_model_bakeoff_20260804.sbatch)
  printf '%s\t%s\n' "$MODEL_KEY" "$JOB"
done
