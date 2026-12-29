#!/usr/bin/env python3
"""Price of a fixed quality level over time. Reads the tasks46 release; no inference.

For each date and each mean-F1 threshold, find the cheapest API model that was
available by that date and reaches the threshold on the 46 release tasks.

Inputs
- output/sidecar/task_ext_20261114_api/cost_table.csv: mean F1 and cost per 1,000
  texts for the 12 API models of release tasks46 (the table behind the page's cost
  figure). Costs are what the November 2026 runs cost, so they are current list
  prices, not the prices at each model's release.
- output/sidecar/price_over_time_20261212/api_release_dates.csv: the date each
  model id was listed on OpenRouter (`created` in https://openrouter.ai/api/v1/models,
  read 2026-12-12). Not checked against the makers' announcements.

Outputs, in output/sidecar/price_over_time_20261212/:
- models.csv: the 12 models with date, mean F1 and both costs.
- frontier.csv: one row per threshold, price basis and date at which the cheapest
  qualifying model changes.
- summary.csv: first and last price per threshold and basis, and the ratio.

Run from the repository root: python3 code/analyze_price_over_time.py
"""

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "output/sidecar/price_over_time_20261212"
RELEASE = REPO / "output/sidecar/release_20261119_tasks46"
THRESHOLDS = [0.65, 0.68, 0.70]
RELEASE_DATE = "2026-11-19"


def main():
    cost = pd.read_csv(REPO / "output/sidecar/task_ext_20261114_api/cost_table.csv")
    dates = pd.read_csv(OUT / "api_release_dates.csv")
    rel = pd.read_csv(RELEASE / "models.csv")
    rel = rel[rel.access == "api"]

    # The cost table must describe the release: same models, same mean F1, same billed cost.
    assert set(cost.model) == set(rel.model) == set(dates.model) and len(cost) == 12
    chk = cost.merge(rel[["model", "mean_task_f1", "cost_usd_upper", "n"]], on="model", suffixes=("", "_rel"))
    assert (chk.mean_task_f1 - chk.mean_task_f1_rel).abs().max() < 1e-9
    assert (chk.cost_usd_run - chk.cost_usd_upper).abs().max() < 1e-6
    assert (chk.n == 4298).all()

    m = cost.merge(dates[["model", "release_date", "date_basis"]], on="model")
    m = m.rename(columns={"cost_per_1k_items": "cost_standard", "cost_per_1k_items_batch": "cost_batch"})
    # A model without a batch endpoint in the release run costs the same in both series.
    m["cost_batch"] = m["cost_batch"].fillna(m["cost_standard"])
    m = m[["model", "release_date", "date_basis", "mean_task_f1", "cost_standard", "cost_batch",
           "has_batch_endpoint"]].sort_values("release_date")
    m.to_csv(OUT / "models.csv", index=False)

    steps, summary = [], []
    for thr in THRESHOLDS:
        ok = m[m.mean_task_f1 >= thr]
        for basis in ("cost_standard", "cost_batch"):
            best = None
            rows = []
            for _, r in ok.iterrows():
                if best is None or r[basis] < best:
                    best = r[basis]
                    rows.append(dict(threshold=thr, basis=basis, date=r.release_date, model=r.model,
                                     mean_task_f1=r.mean_task_f1, cost_per_1k=r[basis]))
            steps += rows
            first, last = rows[0], rows[-1]
            days = (pd.Timestamp(last["date"]) - pd.Timestamp(first["date"])).days
            summary.append(dict(threshold=thr, basis=basis, n_models_reaching=len(ok),
                                first_date=first["date"], first_model=first["model"], first_cost=first["cost_per_1k"],
                                last_date=last["date"], last_model=last["model"], last_cost=last["cost_per_1k"],
                                fold_decline=first["cost_per_1k"] / last["cost_per_1k"], days=days))
    pd.DataFrame(steps).assign(release_date=RELEASE_DATE).to_csv(OUT / "frontier.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    print(m.to_string(index=False))
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
