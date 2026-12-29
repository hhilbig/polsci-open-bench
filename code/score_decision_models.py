#!/usr/bin/env python3
"""Score the decision models against release tasks46_20261119.

Per-task F1 comes from the release scorer (build_refresh_release.compute,
support-only macro F1, malformed answers wrong). A model's per-task F1 does not
depend on the other models in the run, so the decision models are scored on
their own and joined to the release's tasks.csv for the 25 release models. A
check rescores GPT-6 Luna from its raw predictions and requires the release
numbers back.

Scoring rule for decision models (decided 2026-12-11): a decision model is
scored only on tasks where every request was answered (no provider rejection)
and every text fit in the model's listed context length (provider-reported
input tokens <= context). Its mean F1 on those tasks is compared with every
other model's mean F1 on the same tasks.

Writes to output/sidecar/decision_models_20261211/:
  task_f1.csv          per model x task F1, all 39 models
  eligibility.csv      per decision model x task: rejected, max tokens, eligible
  summary.csv          per decision model: own task set, mean F1, rank, best release model
  common_subset.csv    all 39 models on the tasks every decision model is eligible for

Run from the repository root:
    python3 code/score_decision_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "experiments/task_ext_20261114"))
import build_refresh_release as brr  # noqa: E402
import run_decision_models as rdm  # noqa: E402
from task_registry import load_task_definitions  # noqa: E402

RELEASE = REPO / "output/sidecar/release_20261119_tasks46"
PANEL = REPO / "output/sidecar/task_ext_20261114_api/panel_f1_tasks.json"
TAXONOMY = REPO / "experiments/task_ext_20261114/task_categories.csv"
OUT = rdm.ROOT
CHECK_MODEL = "gpt-6-luna"
# API models added for this page only (not in the release): newer versions run on the same
# draw with the same runner and settings (code/ext_api_batch.py), 2026-12-11.
NEW_API = ["gpt-6.2-sol", "gemini-4-hydrogen"]


def task_f1(predictions: pd.DataFrame, task_defs, categories) -> pd.DataFrame:
    result = brr.compute(predictions, task_defs, categories, iterations=10, active_only=True)
    return pd.DataFrame(result["tasks"])[["model", "task", "headline_f1", "n", "malformed"]]


def load_decision(model: str) -> pd.DataFrame:
    paths = [OUT / model / s / "predictions.csv" for s in ("pilot", "remainder")]
    frame = pd.concat([pd.read_csv(p, low_memory=False, dtype={"item_id": str}) for p in paths])
    if len(frame) != rdm.EXPECTED_ITEMS or frame.custom_id.duplicated().any():
        raise ValueError(f"{model}: {len(frame)} rows, expected {rdm.EXPECTED_ITEMS} unique")
    return frame


def check_release_scorer(task_defs, categories, release_tasks: pd.DataFrame) -> float:
    import score_api
    predictions, _ = score_api.load_predictions(partial=True)
    mine = predictions[(predictions.model == CHECK_MODEL) & predictions.task.isin(task_defs)]
    ours = task_f1(mine.reset_index(drop=True), task_defs, categories)
    theirs = release_tasks[release_tasks.model == CHECK_MODEL][["task", "headline_f1"]]
    merged = ours.merge(theirs, on="task", suffixes=("", "_release"), validate="one_to_one")
    diff = float((merged.headline_f1 - merged.headline_f1_release).abs().max())
    if len(merged) != len(task_defs) or diff > 1e-9:
        raise ValueError(f"scorer check failed: {len(merged)} tasks, max diff {diff}")
    return diff


def load_new_api(task_defs) -> tuple[pd.DataFrame, dict[str, float]]:
    """Predictions and billed batch cost per 1,000 items for NEW_API, through the release loader."""
    import score_api
    saved = score_api.API_MODELS
    score_api.API_MODELS = NEW_API
    try:
        predictions, _ = score_api.load_predictions(partial=False)
    finally:
        score_api.API_MODELS = saved
    predictions = predictions[predictions.model.isin(NEW_API)]
    assert set(predictions.model) == set(NEW_API), set(predictions.model)
    costs = {}
    for model in NEW_API:
        billed = sum(json.loads((rdm.API / model / s / "state.json").read_text())["cost_usd"]
                     for s in ("pilot", "remainder"))
        costs[model] = billed / (predictions.model == model).sum() * 1000
    predictions = predictions[predictions.task.isin(task_defs)].reset_index(drop=True)
    return predictions, costs


def main() -> None:
    all_defs = {t["name"]: t for t in load_task_definitions(tasks_dir=rdm.TASK_DIR)}
    task_defs = {n: t for n, t in all_defs.items() if t["label_kind"] != "score"}
    taxonomy = pd.read_csv(TAXONOMY)
    categories = dict(zip(taxonomy.task, taxonomy.category))
    panel = json.loads(PANEL.read_text())
    release_tasks = pd.read_csv(RELEASE / "tasks.csv")
    release_models = pd.read_csv(RELEASE / "models.csv")

    diff = check_release_scorer(task_defs, categories, release_tasks)
    print(f"scorer check: {CHECK_MODEL} reproduces the release per-task F1 (max diff {diff:.1e})")

    frames, eligibility, costs = [], [], {}
    for model, spec in rdm.MODELS.items():
        frame = load_decision(model)
        brr.validate_panel(frame, panel, task_defs)
        frames.append(frame)
        costs[model] = float(frame.cost_usd.sum())
        for task, g in frame.groupby("task"):
            rejected = int(g.parse_error.fillna("").str.startswith("provider_rejected").sum())
            max_tokens = int(g.input_tokens.max())
            eligibility.append(dict(model=model, task=task, items=len(g), rejected=rejected,
                                    max_input_tokens=max_tokens, context=spec["ctx"],
                                    other_malformed=int(g.malformed.sum()) - rejected,
                                    eligible=rejected == 0 and max_tokens <= spec["ctx"]))
    eligibility = pd.DataFrame(eligibility)
    decision = pd.concat(frames, ignore_index=True)
    dec_f1 = task_f1(decision, task_defs, categories)

    new_predictions, new_costs = load_new_api(task_defs)
    new_f1 = task_f1(new_predictions, task_defs, categories)

    rel_f1 = release_tasks[["model", "task", "headline_f1", "n", "malformed"]]
    f1 = pd.concat([rel_f1.assign(group="release"), new_f1.assign(group="new_api"),
                    dec_f1.assign(group="decision")], ignore_index=True)
    f1 = f1.merge(eligibility[["model", "task", "eligible"]], on=["model", "task"], how="left")
    f1["eligible"] = f1.eligible.fillna(True).astype(bool)
    wide = f1.pivot(index="task", columns="model", values="headline_f1")
    ok = f1.pivot(index="task", columns="model", values="eligible")

    summary = []
    for model in rdm.MODELS:
        tasks = sorted(ok.index[ok[model]])
        # Compare with every model that is eligible on all of these tasks.
        peers = [m for m in wide.columns if ok.loc[tasks, m].all()]
        means = wide.loc[tasks, peers].mean().sort_values(ascending=False)
        release_means = means[[m for m in means.index if m in set(release_tasks.model)]]
        summary.append(dict(
            model=model, model_id=rdm.MODELS[model]["id"], tasks=len(tasks),
            excluded_tasks=";".join(sorted(set(wide.index) - set(tasks))),
            mean_task_f1=means[model], rank=int(list(means.index).index(model)) + 1, of=len(means),
            best_release_model=release_means.index[0], best_release_f1=release_means.iloc[0],
            median_release_f1=float(release_means.median()),
            mean_task_f1_all46_rejections_wrong=float(wide[model].mean()),
            cost_usd_run=round(costs[model], 4),
            cost_per_1k_items=round(costs[model] / rdm.EXPECTED_ITEMS * 1000, 4)))
    summary = pd.DataFrame(summary).sort_values("mean_task_f1", ascending=False)

    common = sorted(ok.index[ok[list(rdm.MODELS)].all(axis=1)])
    board = wide.loc[common].mean().sort_values(ascending=False).rename("mean_task_f1").reset_index()
    board["group"] = np.where(board.model.isin(rdm.MODELS), "decision",
                              np.where(board.model.isin(NEW_API), "new_api", "release"))
    release_cost = release_models.set_index("model").cost_usd_upper / release_models.set_index("model").n * 1000
    board["cost_per_1k_items"] = board.model.map(
        {**release_cost.to_dict(), **new_costs,
         **{m: c / rdm.EXPECTED_ITEMS * 1000 for m, c in costs.items()}})
    board.insert(0, "rank", range(1, len(board) + 1))

    f1.to_csv(OUT / "task_f1.csv", index=False, float_format="%.6g")
    eligibility.to_csv(OUT / "eligibility.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    board.to_csv(OUT / "common_subset.csv", index=False, float_format="%.4f")
    print(f"common subset: {len(common)} of {len(wide)} tasks; excluded: "
          f"{sorted(set(wide.index) - set(common))}")
    print(summary.drop(columns=["model_id", "excluded_tasks"]).to_string(index=False))
    print(board.to_string(index=False))


if __name__ == "__main__":
    main()
