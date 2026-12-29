#!/usr/bin/env python3
"""Build the December 2026 draft release: the 25 models of tasks46_20261119 plus models run since.

Local draft, not published. It reuses experiments/task_ext_20261114/build_ext_release.py
(same 4,298 texts, same scorer, same bootstrap) and adds:

- GLM-5.3 Flash, run on 2026-12-12 for the price history;
- the low-cost API models of 2026-12-29 (code/refresh_dec_api.py), each only once
  its pilot and remainder are both collected;
- the open-weight models of the December Hive run, once their predictions are in
  output/sidecar/refresh_dec_hive_20261229/.

It also writes past_models.csv: older models scored on the same texts (the price-history
API runs and the six older small open-weight models), which the page shows as a collapsed list.

The published release folder and its panel and cost table are not touched; this build
writes only to output/sidecar/release_20261229_tasks46_draft/.

Run from the repository root:
    python3 experiments/refresh_dec_20261229/build_dec_release.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments/task_ext_20261114"))
import build_ext_release as bxr  # noqa: E402
import ext_api_batch as eab  # noqa: E402
import price_history_api as ph  # noqa: E402
import refresh_dec_api as rda  # noqa: E402
import score_api  # noqa: E402

OUT = ROOT / "output/sidecar/release_20261229_tasks46_draft"
PRICE = ROOT / "output/sidecar/price_history_20261212"
SMALL = ROOT / "output/sidecar/small_open_gap_20261226"
HIVE = ROOT / "output/sidecar/refresh_dec_hive_20261229"
DATES = ROOT / "experiments/model_release_dates.csv"

# Extra API models: name -> (folder with <model>/<stage>/, spec).
EXTRA_API = {"glm-5.3-flash": (PRICE, ph.MODELS["glm-5.3-flash"])}
EXTRA_API.update({m: (rda.ROOT, spec) for m, spec in rda.MODELS.items()})

PAST_LABELS = {
    "gpt-4o-mini": "GPT-4o mini", "gpt-4o-2024-08-06": "GPT-4o", "qwen-2.5-72b": "Qwen2.5 72B",
    "llama-3.3-70b": "Llama 3.3 70B", "deepseek-v3": "DeepSeek V3", "mistral-small-3": "Mistral Small 3 (24B)",
    "gemma-3-27b": "Gemma 3 27B", "deepseek-v3-0324": "DeepSeek V3 (March 2025)", "gpt-4.1-nano": "GPT-4.1 nano",
    "gpt-4.1-mini": "GPT-4.1 mini", "gpt-4.1": "GPT-4.1", "qwen3-235b": "Qwen3 235B-A22B",
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gpt-oss-120b": "gpt-oss 120B", "gpt-5-nano": "GPT-5 nano",
    "gpt-5-mini": "GPT-5 mini", "gpt-5": "GPT-5", "deepseek-v3.1": "DeepSeek V3.1", "glm-4.6": "GLM-4.6",
    "claude-haiku-4.5": "Claude Haiku 4.5", "deepseek-v3.2": "DeepSeek V3.2", "gemini-3-flash": "Gemini 3 Flash",
    "gpt-5.4-nano": "GPT-5.4 nano", "gpt-5.4-mini": "GPT-5.4 mini", "gemma-4-31b": "Gemma 4 31B (hosted, FP8)",
    "gemma-4-26b": "Gemma 4 26B-A4B", "deepseek-v4-flash": "DeepSeek V4 Flash",
    "qwen2_5_32b_instruct_bf16": "Qwen2.5 32B", "deepseek_r1_distill_qwen_32b_bf16": "DeepSeek R1 Distill 32B",
    "mistral_small_3_1_24b_bf16": "Mistral Small 3.1 (24B)", "qwen3_32b_bf16": "Qwen3 32B",
    "gemma3_27b_it_fp8_dynamic": "Gemma 3 27B (dynamic FP8)", "qwen1_5_32b_chat": "Qwen1.5 32B",
}


def complete_api(model):
    """Both stages collected and at least 99% of the remainder's requests answered.

    A run cut short (for example by the API key's spending limit) leaves fewer
    answered calls than requests and is left out until it is resumed."""
    root = EXTRA_API[model][0]
    if not all((root / model / stage / "predictions.csv").exists() for stage in ("pilot", "remainder")):
        return False
    stage = root / model / "remainder"
    wanted = json.loads((stage / "state.json").read_text())["n_requests"]
    answered = sum('"response"' in line for line in (stage / "calls.jsonl").read_text().splitlines())
    return answered >= 0.99 * wanted


def load_predictions():
    """The 25 release models, then every extra model that is complete, on the same texts."""
    predictions, keep = _load_predictions()
    excluded = set(json.loads((score_api.API / "moderation_excluded.json").read_text()))
    score_tasks = {n for n, t in score_api.score_ext.load_tasks().items() if t["label_kind"] == "score"}
    n_f1 = int((~keep.task.isin(score_tasks)).sum())
    frames = [predictions]
    for model in EXTRA_API:
        if not complete_api(model):
            print(f"not included (not collected): {model}", file=sys.stderr)
            continue
        root = EXTRA_API[model][0]
        frame = pd.concat([pd.read_csv(root / model / stage / "predictions.csv", low_memory=False,
                                       dtype={"item_id": str}) for stage in ("pilot", "remainder")])
        frame = frame[~frame.custom_id.isin(excluded)]
        frame = frame.drop(columns="item_id").merge(keep, on=["custom_id", "task"], validate="one_to_one")
        if len(frame) != n_f1:
            raise ValueError(f"{model}: {len(frame)} of {n_f1} texts found")
        frames.append(frame.assign(model=model))
    for path in sorted(HIVE.glob("*/predictions.csv")):
        frame = pd.read_csv(path, low_memory=False, dtype={"item_id": str})
        frame = frame.merge(keep, on=["task", "item_id"], validate="one_to_one")
        if len(frame) != len(keep):
            raise ValueError(f"{path}: {len(frame)} of {len(keep)} draw items found")
        frames.append(frame.assign(model=path.parent.name))
    return pd.concat(frames, ignore_index=True), keep


def api_provenance(model, rows):
    if model not in EXTRA_API:
        return _api_provenance(model, rows)
    bxr.API = EXTRA_API[model][0]
    try:
        return _api_provenance(model, rows)
    finally:
        bxr.API = score_api.API


def open_provenance(model, tasks):
    if not (HIVE / model).is_dir():
        return _open_provenance(model, tasks)
    bxr.OPEN = HIVE
    try:
        return _open_provenance(model, tasks)
    finally:
        bxr.OPEN = score_api.score_ext.RUN


def spec_for(model, stage):
    return dict(EXTRA_API[model][1]) if model in EXTRA_API else _spec_for(model, stage)


def past_models(in_release):
    """Older models scored on the same texts and not in this release, newest first."""
    old = pd.read_csv(PRICE / "models_all.csv")
    old = old[old.source.str.startswith("run")].assign(access="API")
    old = old.rename(columns={"failed": "unusable"})[["model", "release_date", "mean_task_f1", "unusable", "access"]]
    small = pd.read_csv(SMALL / "scores.csv").rename(columns={"unparsed": "unusable"})
    dates = pd.read_csv(DATES).set_index("model").release_date
    small = small.assign(release_date=small.model.map(dates), access="open-weight")
    small = small[["model", "release_date", "mean_task_f1", "unusable", "access"]]
    out = pd.concat([old, small])
    out = out[~out.model.isin(in_release)]
    assert out.release_date.notna().all() and set(out.model) <= set(PAST_LABELS), sorted(set(out.model) - set(PAST_LABELS))
    out.insert(1, "label", out.model.map(PAST_LABELS))
    return out.sort_values("release_date", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    _api_provenance, _open_provenance, _spec_for = bxr.api_provenance, bxr.open_provenance, eab.spec_for
    _load_predictions = score_api.load_predictions
    eab.MODELS = {**eab.MODELS, **{m: spec for m, (_, spec) in EXTRA_API.items() if complete_api(m)}}
    eab.spec_for = spec_for
    bxr.api_provenance, bxr.open_provenance = api_provenance, open_provenance
    bxr.score_api.load_predictions = load_predictions
    bxr.RELEASE_ID, bxr.OUT = "tasks46_20261229_draft", OUT
    bxr.PANEL, bxr.COSTS = OUT / "panel_f1_tasks.json", OUT / "cost_table.csv"
    bxr.main()

    models = pd.read_csv(OUT / "models.csv")
    old = pd.read_csv(ROOT / "output/sidecar/release_20261119_tasks46/models.csv").set_index("model").mean_task_f1
    both = models.set_index("model").mean_task_f1.reindex(old.index)
    assert (both - old).abs().max() < 1e-9, "the 25 release models must keep their published scores"
    past = past_models(set(models.model))
    past.to_csv(OUT / "past_models.csv", index=False, float_format="%.6f")
    print(models.sort_values("mean_task_f1", ascending=False)[["model", "mean_task_f1", "malformed"]].to_string(index=False))
    print(f"{len(models)} models in the draft release, {len(past)} past models")
