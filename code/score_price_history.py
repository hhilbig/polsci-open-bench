#!/usr/bin/env python3
"""Score the older API models of code/price_history_api.py with the release scorer.

Each model's pilot and remainder predictions (4,298 texts, 46 tasks) are scored
with build_refresh_release.compute, the scorer behind release tasks46 (equal-task
mean F1, support-only macro F1, malformed or failed answers wrong). As a check,
GPT-6 Luna's release predictions are rescored here and must reproduce the mean
F1 in the release.

Writes output/sidecar/price_history_20261212/scores.csv: one row per model with
mean F1, failed and truncated answers, tokens and billed cost.

Run from the repository root:
    python3 code/score_price_history.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import build_refresh_release as brr  # noqa: E402
import price_history_api as pha  # noqa: E402
from task_registry import load_task_definitions  # noqa: E402

RELEASE = REPO / "output/sidecar/release_20261119_tasks46"
OLD_API = REPO / "output/sidecar/task_ext_20261114_api"
CHECK_MODEL = "gpt-6-luna"
ITERATIONS = 2000
REFERENCE = "gpt-4o-2024-08-06"  # paired differences are reported against this model


def load(root, model, keep):
    frame = pd.concat([pd.read_csv(root / model / s / "predictions.csv", low_memory=False, dtype={"item_id": str})
                       for s in ("pilot", "remainder")])
    frame = frame.drop(columns="item_id").merge(keep, on=["custom_id", "task"], validate="one_to_one")
    assert len(frame) == len(keep), (model, len(frame))
    return frame


def main():
    task_defs = {t["name"]: t for t in load_task_definitions(tasks_dir=pha.ext.TASK_DIR)}
    draw = json.loads(pha.ext.DRAW.read_text())["rows"]
    excluded = set(json.loads(pha.ext.MODERATION_EXCLUDED.read_text()))
    keep = pd.DataFrame([dict(custom_id=f"x{i:05d}", task=r["task"], item_id=str(r["open_item_id"]))
                         for i, r in enumerate(draw)
                         if f"x{i:05d}" not in excluded and task_defs[r["task"]]["label_kind"] != "score"])
    assert len(keep) == 4298 and keep.task.nunique() == 46
    categories = dict(pd.read_csv(REPO / "experiments/task_ext_20261114/task_categories.csv")[["task", "category"]].values)

    done = [m for m in pha.MODELS
            if all((pha.ROOT / m / s / "predictions.csv").exists() for s in ("pilot", "remainder"))]
    release_api = pd.read_csv(RELEASE / "models.csv").query("access == 'api'").model.tolist()
    assert CHECK_MODEL in release_api and len(release_api) == 12
    frames = [load(pha.ROOT, m, keep) for m in done] + [load(OLD_API, m, keep) for m in release_api]
    result = brr.compute(pd.concat(frames, ignore_index=True), task_defs, categories, ITERATIONS, active_only=True)
    f1 = {r["model"]: r["mean_task_f1"] for r in result["models"]}
    released = pd.read_csv(RELEASE / "models.csv").set_index("model").mean_task_f1[CHECK_MODEL]
    assert abs(f1[CHECK_MODEL] - released) < 1e-9, (f1[CHECK_MODEL], released)
    # All 12 release models must reproduce their release score; then the paired item-bootstrap
    # difference of every model against the reference model is comparable across both runs.
    rel = pd.read_csv(RELEASE / "models.csv").set_index("model").mean_task_f1
    assert all(abs(f1[m] - rel[m]) < 1e-9 for m in release_api)
    ci = {r["model"]: (r["item_ci_low"], r["item_ci_high"]) for r in result["models"]}
    pairs = pd.DataFrame([r for r in result["pairs"] if r["reference"] == REFERENCE])
    pairs = pairs[["model", "reference", "difference", "item_ci_low", "item_ci_high"]]
    pairs["matches_reference"] = pairs.item_ci_high >= 0  # interval does not lie wholly below zero
    pairs.sort_values("difference", ascending=False).to_csv(pha.ROOT / "pairs_vs_gpt4o.csv", index=False)

    rows = []
    for m, frame in zip(done, frames):
        states = [json.loads((pha.ROOT / m / s / "state.json").read_text()) for s in ("pilot", "remainder")]
        bad = frame.parse_error.notna() & (frame.parse_error.astype(str) != "")
        rows.append(dict(model=m, model_id=pha.MODELS[m]["id"], route=pha.MODELS[m]["mode"],
                         host=pha.MODELS[m].get("host"), n=len(frame), mean_task_f1=f1[m],
                         item_ci_low=ci[m][0], item_ci_high=ci[m][1],
                         failed=int(bad.sum()), truncated=int(frame.truncated.fillna(False).astype(bool).sum()),
                         input_tokens=int(pd.to_numeric(frame.input_tokens, errors="coerce").sum()),
                         output_tokens=int(pd.to_numeric(frame.output_tokens, errors="coerce").sum()),
                         reasoning_tokens=int(pd.to_numeric(frame.get("reasoning_tokens"), errors="coerce").fillna(0).sum()),
                         cost_usd_run=sum(s.get("cost_usd") or 0.0 for s in states),
                         returned_models=";".join(sorted({str(x) for x in frame.returned_model.dropna()})),
                         providers=";".join(sorted({str(x) for x in frame.provider.dropna()}))))
    out = pd.DataFrame(rows).sort_values("mean_task_f1", ascending=False)
    out.to_csv(pha.ROOT / "scores.csv", index=False)
    print(out[["model", "mean_task_f1", "failed", "truncated", "cost_usd_run"]].to_string(index=False))
    print(f"check: {CHECK_MODEL} rescored {f1[CHECK_MODEL]:.6f} = release {released:.6f}")
    print(f"{len(done)} of {len(pha.MODELS)} models scored; billed ${out.cost_usd_run.sum():.2f}")


if __name__ == "__main__":
    main()
