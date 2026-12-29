#!/bin/bash -l
# Submit one model of the December 2026 refresh Hive run: new open-weight models on the
# 47 task pools of the tasks46 release (23,413 items), release runner at commit 2cae5cb,
# vLLM 0.36.0 (first run writes the runtime lock). One Blackwell on low (preemptible; the
# runner resumes per task).
# Run on Hive: submit.sh MODEL_KEY [extra sbatch args]
# Pilot: LIMIT_ITEMS=2 RUN_ROOT=$P/output/sidecar/refresh_dec_hive_20261229_pilot submit.sh MODEL_KEY
set -euo pipefail
MODEL_KEY=$1; shift
P=/nfs/hive/scratch/$USER/polsci-smallopen-20261226
S=/nfs/hive/scratch/$USER
cd "$P"
RUN_ROOT=${RUN_ROOT:-$P/output/sidecar/refresh_dec_hive_20261229}
EXPORTS="ALL,MODEL_KEY=$MODEL_KEY,PROJECT_ROOT=$P,RUN_ROOT=$RUN_ROOT,OFFLINE_INSTALL=0"
EXPORTS="$EXPORTS,CONFIG_PATH=$P/experiments/refresh_dec_hive_20261229/vllm036.yaml"
EXPORTS="$EXPORTS,BAKEOFF_RUNTIME_LOCK=$S/polsci-bakeoff-vllm-0.36.0-py312-cuda1303-blackwell.freeze.txt"
EXPORTS="$EXPORTS,BAKEOFF_RUNTIME_BASE_LOCK=$S/none-0.36-base.freeze.txt,BAKEOFF_VLLM_VERSION=0.36.0"
EXPORTS="$EXPORTS,CUDA_TOOLKIT_META_VERSION=13.0.3,TORCH_BACKEND=cu130"
EXPORTS="$EXPORTS,VLLM_CACHE_ROOT=$S/vllm-cache-dec,XDG_CACHE_HOME=$S/xdg-cache-dec,TRITON_CACHE_DIR=$S/triton-cache-dec"
EXPORTS="$EXPORTS,HF_TOKEN_PATH=$HOME/.cache/huggingface/token"
[[ -n "${LIMIT_ITEMS:-}" ]] && EXPORTS="$EXPORTS,LIMIT_ITEMS=$LIMIT_ITEMS"
sbatch --parsable --account=publicgrp --partition=low --requeue --nodes=1 --gpus=6000_blackwell:1 \
  --exclude=hive-as-11-2-39 --cpus-per-task=2 --mem=96G --time=${TIME:-1-00:00:00} \
  --job-name="rdh-${MODEL_KEY:0:20}" --output="$P/logs/%x_%j.log" "$@" \
  --export=$EXPORTS \
  experiments/hive_model_bakeoff_20260804.sbatch
