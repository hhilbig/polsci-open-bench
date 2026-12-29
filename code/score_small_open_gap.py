#!/usr/bin/env python3
"""Score the six older small open-weight models run on Hive on 2026-12-28.

The models ran the full task pools (23,413 texts) with the release's Hive config.
They are scored here on the 4,298 release texts (46 tasks) with the release scorer
(build_refresh_release.compute: equal-task mean F1, support-only macro F1, malformed
answers wrong). As a check, Gemma 4 31B's release predictions are rescored and must
reproduce the mean F1 in the release.

Writes output/sidecar/small_open_gap_20261226/scores.csv.

Run from the repository root:
    python3 code/score_small_open_gap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import build_refresh_release as brr  # noqa: E402
from task_registry import load_task_definitions  # noqa: E402

RELEASE = REPO / "output/sidecar/release_20261119_tasks46"
API = REPO / "output/sidecar/task_ext_20261114_api"
OPEN = REPO / "output/sidecar/task_ext_20261114_r2"
OUT = REPO / "output/sidecar/small_open_gap_20261226"
NEW = OUT / "hive"
TASK_DIR = REPO / "tasks_ext_v2_20261114"
CHECK_MODEL = "gemma4_31b_it_qat_w4a16"
ITERATIONS = 2000


def load(path, keep):
    frame = pd.read_csv(path, low_memory=False, dtype={"item_id": str})
    frame = frame.merge(keep, on=["task", "item_id"], validate="one_to_one")
    assert len(frame) == len(keep), (path, len(frame))
    return frame


def main():
    task_defs = {t["name"]: t for t in load_task_definitions(tasks_dir=TASK_DIR)}
    draw = json.loads((API / "draw.json").read_text())["rows"]
    excluded = set(json.loads((API / "moderation_excluded.json").read_text()))
    keep = pd.DataFrame([dict(custom_id=f"x{i:05d}", task=r["task"], item_id=str(r["open_item_id"]))
                         for i, r in enumerate(draw)
                         if f"x{i:05d}" not in excluded and task_defs[r["task"]]["label_kind"] != "score"])
    assert len(keep) == 4298 and keep.task.nunique() == 46
    categories = dict(pd.read_csv(REPO / "experiments/task_ext_20261114/task_categories.csv")[["task", "category"]].values)

    models = sorted(p.parent.name for p in NEW.glob("*/predictions.csv"))
    assert len(models) == 6, models
    frames = [load(NEW / m / "predictions.csv", keep) for m in models]
    frames.append(load(OPEN / CHECK_MODEL / "predictions.csv", keep))
    result = brr.compute(pd.concat(frames, ignore_index=True), task_defs, categories, ITERATIONS, active_only=True)
    by_model = {r["model"]: r for r in result["models"]}
    released = pd.read_csv(RELEASE / "models.csv").set_index("model").mean_task_f1[CHECK_MODEL]
    assert abs(by_model[CHECK_MODEL]["mean_task_f1"] - released) < 1e-9, (by_model[CHECK_MODEL]["mean_task_f1"], released)

    rows = []
    for m, frame in zip(models, frames):
        meta = json.loads((NEW / m / "run_metadata.json").read_text())
        bad = frame.parse_error.notna() & (frame.parse_error.astype(str) != "")
        rows.append(dict(model=m, model_id=meta["model_id"], revision=meta["revision"], n=len(frame),
                         mean_task_f1=by_model[m]["mean_task_f1"], item_ci_low=by_model[m]["item_ci_low"],
                         item_ci_high=by_model[m]["item_ci_high"], unparsed=int(bad.sum()),
                         gpu=meta["gpu_before_load"]["gpus"][0]["name"],
                         benchmark_commit=meta.get("benchmark_commit"), config_sha256=meta.get("config_sha256")))
    out = pd.DataFrame(rows).sort_values("mean_task_f1", ascending=False)
    out.to_csv(OUT / "scores.csv", index=False)
    print(out[["model", "mean_task_f1", "item_ci_low", "item_ci_high", "unparsed", "gpu"]].to_string(index=False))
    print(f"check: {CHECK_MODEL} rescored {by_model[CHECK_MODEL]['mean_task_f1']:.6f} = release {released:.6f}")


if __name__ == "__main__":
    main()
