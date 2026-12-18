#!/usr/bin/env python3
"""Older API models on the 46-task release texts, for the price-over-time figure.

Hanno approved this run on 2026-12-12 with a $50 cap. It adds 19 API models
released between July 2024 and April 2026 to the 12 that are in release tasks46,
so the price of a fixed mean F1 can be followed over a longer period.

Same items, prompts and schemas as code/ext_api_batch.py (draw.json of the
2026-11-14 task pool), minus what the release does not score: the numeric-score
task and the two texts OpenRouter's moderation kept out of the Anthropic batches.
That leaves the release's 4,298 texts per model.

Settings follow the release's rule for small models: no reasoning where the model
allows it, lowest effort where reasoning is mandatory (GPT-5 family: "minimal"),
temperature 0 where the model accepts it. Models with a batch listing on
OpenRouter run as batches; the others run one request at a time, pinned to one
host. Prices in MODELS are OpenRouter's listings on 2026-12-12 for the route used.

Usage (from the repository root):
  python3 code/price_history_api.py budget --stage pilot
  python3 code/price_history_api.py submit --stage pilot --cost-cap-usd 50
  python3 code/price_history_api.py watch  --stage pilot
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import ext_api_batch as ext  # noqa: E402
import refresh_openrouter_batch as rob  # noqa: E402
from run_registry import DEFAULT_STATUS_MD, append_event, render_markdown  # noqa: E402
from task_registry import load_task_definitions  # noqa: E402

ROOT = REPO / "output" / "sidecar" / "price_history_20261212"
RUN_ID = "price-history-api-20261212"
OFF, MINIMAL = {"effort": "none"}, {"effort": "minimal"}

# reasoning=None: the model has no reasoning setting, so none is sent.
MODELS = {
    # OpenAI, no reasoning setting. OpenRouter lists batch versions of GPT-4o mini,
    # GPT-4.1, GPT-4.1 mini, GPT-5.4 mini and nano and Claude Haiku 4.5, but they need the user's own OpenAI key (HTTP 404 on
    # 2026-12-12), so these run one request at a time at the standard price.
    "gpt-4o-2024-08-06": dict(id="openai/gpt-4o-2024-08-06", mode="sync", host="openai", reasoning=None,
                              max_tokens=256, temperature=0, usd_in=2.5, usd_out=10.0),
    "gpt-4o-mini": dict(id="openai/gpt-4o-mini", mode="sync", host="openai", reasoning=None,
                        max_tokens=256, temperature=0, usd_in=0.15, usd_out=0.6),
    "gpt-4.1": dict(id="openai/gpt-4.1", mode="sync", host="openai", reasoning=None,
                    max_tokens=256, temperature=0, usd_in=2.0, usd_out=8.0),
    "gpt-4.1-mini": dict(id="openai/gpt-4.1-mini", mode="sync", host="openai", reasoning=None,
                         max_tokens=256, temperature=0, usd_in=0.4, usd_out=1.6),
    "gpt-4.1-nano": dict(id="openai/gpt-4.1-nano", mode="sync", host="azure", reasoning=None,
                         max_tokens=256, temperature=0, usd_in=0.1, usd_out=0.4),
    # GPT-5 family: reasoning is mandatory, lowest effort is "minimal". No temperature.
    "gpt-5": dict(id="openai/gpt-5", mode="sync", host="azure", reasoning=MINIMAL,
                  max_tokens=1024, usd_in=1.25, usd_out=10.0),
    "gpt-5-mini": dict(id="openai/gpt-5-mini", mode="sync", host="azure", reasoning=MINIMAL,
                       max_tokens=1024, usd_in=0.25, usd_out=2.0),
    "gpt-5-nano": dict(id="openai/gpt-5-nano", mode="sync", host="azure", reasoning=MINIMAL,
                       max_tokens=1024, usd_in=0.05, usd_out=0.4),
    "gpt-5.4-mini": dict(id="openai/gpt-5.4-mini", mode="sync", host="openai", reasoning=OFF,
                         max_tokens=256, usd_in=0.75, usd_out=4.5),
    "gpt-5.4-nano": dict(id="openai/gpt-5.4-nano", mode="sync", host="openai", reasoning=OFF,
                         max_tokens=256, usd_in=0.2, usd_out=1.25),
    "claude-haiku-4.5": dict(id="anthropic/claude-haiku-4.5", mode="sync", host="anthropic", reasoning=OFF,
                             max_tokens=256, usd_in=1.0, usd_out=5.0, cache_marker=True),
    "gemini-2.5-flash-lite": dict(id="google/gemini-2.5-flash-lite", mode="sync", host="google-ai-studio",
                                  reasoning=OFF, max_tokens=256, temperature=0, usd_in=0.1, usd_out=0.4),
    "gemini-3-flash": dict(id="google/gemini-3-flash-preview", mode="batch", reasoning=OFF,
                           max_tokens=256, temperature=0, usd_in=0.25, usd_out=1.5, split_by_task=True),
    # Open-weight DeepSeek and GLM checkpoints served by third-party hosts.
    "deepseek-v3": dict(id="deepseek/deepseek-chat", mode="sync", host="deepinfra/fp4", reasoning=None,
                        max_tokens=256, temperature=0, usd_in=0.32, usd_out=0.89),
    "deepseek-v3-0324": dict(id="deepseek/deepseek-chat-v3-0324", mode="sync", host="siliconflow/fp8",
                             reasoning=None, max_tokens=256, temperature=0, usd_in=0.25, usd_out=1.0),
    "deepseek-v3.1": dict(id="deepseek/deepseek-chat-v3.1", mode="sync", host="deepinfra/fp4", reasoning=OFF,
                          max_tokens=256, temperature=0, usd_in=0.25, usd_out=0.95),
    "deepseek-v3.2": dict(id="deepseek/deepseek-v3.2", mode="sync", host="deepinfra/fp4", reasoning=OFF,
                          max_tokens=256, temperature=0, usd_in=0.26, usd_out=0.38),
    "deepseek-v4-flash": dict(id="deepseek/deepseek-v4-flash", mode="sync", host="deepinfra/fp8", reasoning=OFF,
                              max_tokens=256, temperature=0, usd_in=0.09, usd_out=0.18),
    # GLM-4.6's only host with strict JSON schemas is DeepInfra's flex tier.
    "glm-4.6": dict(id="z-ai/glm-4.6", mode="sync", host="deepinfra/fp4/flex", reasoning=OFF,
                    max_tokens=256, temperature=0, usd_in=0.4, usd_out=1.6),
    # Older small open-weight models, added to test whether a cheap 2024 model already reached 0.65.
    "mistral-small-3": dict(id="mistralai/mistral-small-24b-instruct-2501", mode="sync", host="deepinfra/fp8",
                            reasoning=None, max_tokens=256, temperature=0, usd_in=0.05, usd_out=0.08),
    "llama-3.3-70b": dict(id="meta-llama/llama-3.3-70b-instruct", mode="sync", host="deepinfra/turbo",
                          reasoning=None, max_tokens=256, temperature=0, usd_in=0.1, usd_out=0.32),
    "qwen-2.5-72b": dict(id="qwen/qwen-2.5-72b-instruct", mode="sync", host="deepinfra/fp8",
                         reasoning=None, max_tokens=256, temperature=0, usd_in=0.36, usd_out=0.4),
    # Cheap models that could move the price line, added 2026-12-18. Gemma 4 31B is also in the
    # release (run on Hive); here it gets a score and a billed price from the same host.
    "gemma-4-31b": dict(id="google/gemma-4-31b-it", mode="sync", host="deepinfra/fp8", reasoning=OFF,
                        max_tokens=256, temperature=0, usd_in=0.2, usd_out=0.4),
    "gemma-3-27b": dict(id="google/gemma-3-27b-it", mode="sync", host="deepinfra/fp8", reasoning=None,
                        max_tokens=256, temperature=0, usd_in=0.08, usd_out=0.16),
    "qwen3-235b": dict(id="qwen/qwen3-235b-a22b-2507", mode="sync", host="deepinfra/fp8", reasoning=None,
                       max_tokens=256, temperature=0, usd_in=0.09, usd_out=0.55),
    "gpt-oss-120b": dict(id="openai/gpt-oss-120b", mode="sync", host="deepinfra/bf16",
                         reasoning={"effort": "low"}, max_tokens=1024, temperature=0,
                         usd_in=0.037, usd_out=0.17),
    "gemma-4-26b": dict(id="google/gemma-4-26b-a4b-it", mode="sync", host="chutes/fp4", reasoning=OFF,
                        max_tokens=256, temperature=0, usd_in=0.04, usd_out=0.146),
    "glm-5.3-flash": dict(id="z-ai/glm-5.3-flash", mode="sync", host="wafer/us", reasoning={"effort": "low"},
                          max_tokens=1024, temperature=0, usd_in=0.042, usd_out=0.184),
}


def build_body(spec, task, item):
    body = rob.build_body({**spec, "reasoning": spec["reasoning"] or OFF}, task, item)
    if spec["reasoning"] is None:
        del body["reasoning"]
    if spec.get("cache_marker"):
        text = body["messages"][0]["content"]
        body["messages"][0]["content"] = [
            {"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    return body


def load_requests(model, stage):
    excluded = set(json.loads(ext.MODERATION_EXCLUDED.read_text()))
    draw = json.loads(ext.DRAW.read_text())
    tasks = {t["name"]: t for t in load_task_definitions(tasks_dir=ext.TASK_DIR)}
    out = []
    for i, row in enumerate(draw["rows"]):
        cid = f"x{i:05d}"
        if tasks[row["task"]]["label_kind"] == "score" or cid in excluded:
            continue
        if row["pilot"] == (stage == "pilot"):
            out.append({"custom_id": cid, "task": row["task"], "item": row["item"],
                        "body": build_body(MODELS[model], tasks[row["task"]], row["item"])})
    return out, tasks


def reservation(model, stage, requests, root=None):
    """Pilot: worst case. Remainder: list price without prompt caching, from the
    pilot's measured input tokens per request byte and 1.5 times its mean output."""
    spec = MODELS[model]
    if stage == "pilot":
        return rob.worst_case_usd(spec, requests)
    import pandas as pd
    pilot = pd.read_csv(ROOT / model / "pilot" / "predictions.csv")
    pilot = pilot[pilot.input_tokens > 0]
    size = lambda rs: sum(len(json.dumps(r["body"], ensure_ascii=False).encode()) for r in rs)  # noqa: E731
    sent = [r for r in load_requests(model, "pilot")[0] if r["custom_id"] in set(pilot.custom_id)]
    input_tokens = pilot.input_tokens.sum() / size(sent) * size(requests)
    output_tokens = 1.5 * pilot.output_tokens.mean() * len(requests)
    return (input_tokens * spec["usd_in"] + output_tokens * spec["usd_out"]) / 1e6


def register(note, status="running", cap=None):
    append_event(run_id=RUN_ID, event="update", status=status, host="local-mac",
                 runner="code/price_history_api.py", model_scope=",".join(MODELS),
                 task_scope="46_tasks:task_ext_20261114_api_draw minus score task and 2 moderated texts:"
                            "40_pilot_then_4258_remainder",
                 batch_sizes="one batch per model and stage (Gemini 3 Flash: per task); others one request at a time",
                 output=str(ROOT.relative_to(REPO)), log=str((ROOT / "run.log").relative_to(REPO)),
                 cost_cap_usd=cap, note=note)
    render_markdown(status_path=DEFAULT_STATUS_MD)


def jobstatus(**kw):
    import subprocess
    args = [f"--{k}={v}" for k, v in kw.items()]
    subprocess.run(["jobstatus", "set", "polsci-price-history", "--project", "polsci-open-bench",
                    "--task", "Run 19 older API models on the benchmark for the price-over-time figure",
                    "--unit", "models", "--host", "this-mac", *args], check=False)


if __name__ == "__main__":
    ext.install()
    rob.ROOT = ROOT
    rob.MODELS = MODELS
    rob.RUN_ID = RUN_ID
    rob.load_requests = load_requests
    rob.reservation = reservation
    rob.register = register
    rob.jobstatus = jobstatus
    rob.main()
