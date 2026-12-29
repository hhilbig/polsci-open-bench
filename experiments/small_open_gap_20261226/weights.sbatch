#!/bin/bash -l
#SBATCH --job-name=sog-weights
#SBATCH --account=publicgrp
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/hive/scratch/hhilbig/polsci-smallopen-20261226/logs/%x_%j.log
# CPU-only: download the six older small open-weight models of the small-open-gap
# run at the revisions pinned in experiments/task_ext_20261114/vllm026.yaml (their
# cached copies were removed from Hive scratch), then check that no snapshot file
# is a dangling link. One model at a time.
set -euo pipefail
W=/scratch/$USER/weights_$SLURM_JOB_ID; mkdir -p "$W"
export PATH=/nfs/hive/scratch/$USER/uvbin:$PATH UV_CACHE_DIR=$W/uvcache
export UV_PYTHON_INSTALL_DIR=/nfs/hive/scratch/$USER/uvpython-3.12
export HF_HOME=/nfs/hive/scratch/$USER/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export HF_XET_HIGH_PERFORMANCE=1
uv venv --clear "$W/venv" --python 3.12 && source "$W/venv/bin/activate"
for i in 1 2 3; do uv pip install -q "huggingface_hub[hf_xet]==1.1.4" "PyYAML==6.0.3" && break || sleep 20; done
python - <<'PY'
import sys, time
import yaml
from pathlib import Path
from huggingface_hub import snapshot_download
KEYS = ["qwen1_5_32b_chat", "qwen2_5_32b_instruct_bf16", "deepseek_r1_distill_qwen_32b_bf16",
        "mistral_small_3_1_24b_bf16", "gemma3_27b_it_fp8_dynamic", "qwen3_32b_bf16"]
CONFIG = Path("/nfs/hive/scratch/hhilbig/polsci-smallopen-20261226/experiments/task_ext_20261114/vllm026.yaml")
models = yaml.safe_load(CONFIG.read_text())["models"]
MODELS = [(models[k]["model_id"], models[k]["revision"]) for k in KEYS]
failed = 0
for repo, rev in MODELS:
    t = time.time()
    for attempt in range(5):
        try:
            path = Path(snapshot_download(repo_id=repo, revision=rev, max_workers=4))
            break
        except Exception as exc:
            print(f"{repo} attempt {attempt+1} failed: {exc}", flush=True); time.sleep(60)
    else:
        print(f"FAILED {repo}", flush=True); failed += 1; continue
    files = [p for p in path.rglob("*") if not p.is_dir()]
    dangling = [p.name for p in files if not p.exists()]
    size = sum(p.stat().st_size for p in files if p.exists())
    failed += bool(dangling)
    print(f"OK {repo}@{rev[:8]} files={len(files)} dangling={len(dangling)} "
          f"size={size/1e9:.1f}GB minutes={(time.time()-t)/60:.1f}", flush=True)
sys.exit(1 if failed else 0)
PY
df -h /nfs/hive/scratch | tail -1
echo WEIGHTS_DONE
