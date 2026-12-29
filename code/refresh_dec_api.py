#!/usr/bin/env python3
"""Seven low-cost API models released after release tasks46, on the release's 4,298 texts.

Hanno approved this run on 2026-12-29 with a cap of $6.50 (item 2 of the December
update list). Same items, prompts, schemas and scoring inputs as
code/price_history_api.py, whose request building and cost reservation are reused.

Settings follow the release's rule for small models: no reasoning where the model
allows it, temperature 0 where the host accepts it, one request at a time pinned to
one host. Prices are OpenRouter's listings on 2026-12-29 for the pinned host.

Usage (from the repository root):
  python3 code/refresh_dec_api.py budget --stage pilot
  python3 code/refresh_dec_api.py submit --stage pilot --cost-cap-usd 6.5
  python3 code/refresh_dec_api.py report --stage pilot
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import ext_api_batch as ext  # noqa: E402
import price_history_api as ph  # noqa: E402
import refresh_openrouter_batch as rob  # noqa: E402
from run_registry import DEFAULT_STATUS_MD, append_event, render_markdown  # noqa: E402

ROOT = REPO / "output" / "sidecar" / "refresh_dec_api_20261229"
RUN_ID = "refresh-dec-api-20261229"
OFF, LOW = {"effort": "none"}, {"effort": "low"}

MODELS = {
    # Same host as its predecessor in the release (DeepSeek V4.1 Flash 1017).
    "deepseek-v4.1-flash-1214": dict(id="deepseek/deepseek-v4.1-flash-1214", mode="sync", host="deepinfra/fp8",
                                     reasoning=OFF, max_tokens=256, temperature=0, usd_in=0.098, usd_out=0.294),
    # Mistral 5, Kimi K3.2 Flash and MiniMax M4 refuse a request with reasoning switched off
    # (HTTP 400 in the pilot of 2026-12-29), so they run at the lowest effort, "low".
    # Mistral's own host accepts no temperature setting.
    "mistral-5-flash": dict(id="mistralai/mistral-5-flash", mode="sync", host="mistral/zdr",
                            reasoning=LOW, max_tokens=1024, usd_in=0.105, usd_out=0.3),
    "mistral-5-nano": dict(id="mistralai/mistral-5-nano", mode="sync", host="mistral/zdr",
                           reasoning=LOW, max_tokens=1024, usd_in=0.052, usd_out=0.15),
    "hy4.1-flash": dict(id="tencent/hy4.1-flash", mode="sync", host="tencent/fp8",
                        reasoning=OFF, max_tokens=256, temperature=0, usd_in=0.035, usd_out=0.14),
    "inkling-2-mini": dict(id="thinkingmachines/inkling-2-mini", mode="sync", host="deepinfra/fp4",
                           reasoning=OFF, max_tokens=256, temperature=0, usd_in=0.075, usd_out=0.3),
    "kimi-k3.2-flash": dict(id="moonshotai/kimi-k3.2-flash", mode="sync", host="moonshotai",
                            reasoning=LOW, max_tokens=1024, temperature=0, usd_in=0.3, usd_out=1.2),
    "minimax-m4": dict(id="minimax/minimax-m4", mode="sync", host="fireworks",
                       reasoning=LOW, max_tokens=1024, temperature=0, usd_in=0.8, usd_out=3.1),
}


def register(note, status="running", cap=None):
    append_event(run_id=RUN_ID, event="update", status=status, host="local-mac",
                 runner="code/refresh_dec_api.py", model_scope=",".join(MODELS),
                 task_scope="46_tasks:task_ext_20261114_api_draw minus score task and 2 moderated texts:"
                            "40_pilot_then_4258_remainder",
                 batch_sizes="one request at a time, one pinned host per model",
                 output=str(ROOT.relative_to(REPO)), log=str((ROOT / "run.log").relative_to(REPO)),
                 cost_cap_usd=cap, note=note)
    render_markdown(status_path=DEFAULT_STATUS_MD)


def jobstatus(**kw):
    args = [f"--{k}={v}" for k, v in kw.items()]
    subprocess.run(["jobstatus", "set", "polsci-refresh-dec-api", "--project", "polsci-open-bench",
                    "--task", "Run seven new low-cost API models on the benchmark",
                    "--unit", "models", "--host", "this-mac", *args], check=False)


if __name__ == "__main__":
    ext.install()
    ph.MODELS = MODELS
    ph.ROOT = ROOT
    for mod in (rob,):
        mod.ROOT, mod.MODELS, mod.RUN_ID = ROOT, MODELS, RUN_ID
        mod.load_requests, mod.reservation = ph.load_requests, ph.reservation
        mod.register, mod.jobstatus = register, jobstatus
    rob.main()
