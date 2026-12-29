#!/bin/bash -l
# Submit one model of the small-open-gap run (2026-12-26): older open-weight
# models under 40B parameters on the 47 tasks of the tasks46 release, with the
# release's own config (experiments/task_ext_20261114/vllm026.yaml, full loader
# pools, 23,413 items) so the scores are comparable with the release's Hive models.
# Run on Hive: submit.sh MODEL_KEY [extra sbatch args]
# Pilot: LIMIT_ITEMS=2 RUN_ROOT=$P/output/sidecar/small_open_gap_20261226_pilot submit.sh MODEL_KEY
# One Blackwell on high (non-preemptible), as in the release run.
set -euo pipefail
MODEL_KEY=$1; shift
P=/nfs/hive/scratch/$USER/polsci-smallopen-20261226
S=/nfs/hive/scratch/$USER
cd "$P"
RUN_ROOT=${RUN_ROOT:-$P/output/sidecar/small_open_gap_20261226}
EXPORTS="ALL,MODEL_KEY=$MODEL_KEY,PROJECT_ROOT=$P,RUN_ROOT=$RUN_ROOT,OFFLINE_INSTALL=0"
EXPORTS="$EXPORTS,CONFIG_PATH=$P/experiments/small_open_gap_20261226/vllm026_release.yaml"
EXPORTS="$EXPORTS,BAKEOFF_RUNTIME_LOCK=$S/polsci-bakeoff-vllm-0.26.0-py312-cuda130-matched-v2.freeze.txt"
EXPORTS="$EXPORTS,CUDA_TOOLKIT_META_VERSION=13.0.2,TORCH_BACKEND=cu130"
EXPORTS="$EXPORTS,VLLM_CACHE_ROOT=$S/vllm-cache-nov,XDG_CACHE_HOME=$S/xdg-cache-nov,TRITON_CACHE_DIR=$S/triton-cache-nov"
EXPORTS="$EXPORTS,HF_TOKEN_PATH=$HOME/.cache/huggingface/token"
[[ -n "${LIMIT_ITEMS:-}" ]] && EXPORTS="$EXPORTS,LIMIT_ITEMS=$LIMIT_ITEMS"
sbatch --parsable --account=publicgrp --partition=high --nodes=1 --gpus=6000_blackwell:1 \
  --cpus-per-task=2 --mem=96G --time=${TIME:-1-00:00:00} \
  --job-name="sog-${MODEL_KEY:0:20}" --output="$P/logs/%x_%j.log" "$@" \
  --export=$EXPORTS \
  experiments/hive_model_bakeoff_20260804.sbatch
