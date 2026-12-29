#!/usr/bin/env python3
"""Price of a fixed quality level, July 2024 to October 2026. No inference.

Combines the 12 API models of release tasks46 with the older API models run on the
same 4,298 texts on 2026-12-12 (code/price_history_api.py, code/score_price_history.py).
For each date and each mean-F1 threshold, find the cheapest model that was available
by that date and reaches the threshold. Also: the best mean F1 available at each date,
at any price and under a fixed price per 1,000 texts.

Cost is the standard (non-batch) price per 1,000 texts as billed in November and
December 2026: for a run through a batch endpoint, twice the billed amount. These are
today's prices, not the prices at each model's release. Dates are OpenRouter listing
dates (`created` in https://openrouter.ai/api/v1/models, read 2026-12-12).

Inputs
- output/sidecar/price_over_time_20261212/models.csv (release models; analyze_price_over_time.py)
- output/sidecar/price_history_20261212/scores.csv (older models; score_price_history.py)

Outputs, in output/sidecar/price_history_20261212/:
- models_all.csv, frontier.csv, summary.csv, best_quality.csv

Run from the repository root: python3 code/analyze_price_history.py
"""

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "output/sidecar/price_history_20261212"
DISCOUNT_HOST = ["gemma-4-26b", "glm-5.3-flash"]
THRESHOLDS = [0.65, 0.67, 0.68]
PRICE_CAPS = [0.30]
END_DATE = "2026-11-19"  # release date of tasks46
N_ITEMS = 4298
REFERENCE = "gpt-4o-2024-08-06"
MARGIN = 0.01

DATES = {
    "gpt-4o-mini": "2024-07-17", "gpt-4o-2024-08-06": "2024-08-05", "deepseek-v3": "2024-12-26",
    "deepseek-v3-0324": "2025-03-24", "gpt-4.1": "2025-04-14", "gpt-4.1-mini": "2025-04-14",
    "gpt-4.1-nano": "2025-04-14", "gemini-2.5-flash-lite": "2025-07-22", "gpt-5": "2025-08-07",
    "gpt-5-mini": "2025-08-07", "gpt-5-nano": "2025-08-07", "deepseek-v3.1": "2025-08-21",
    "glm-4.6": "2025-09-30", "claude-haiku-4.5": "2025-10-15", "deepseek-v3.2": "2025-12-01",
    "gemini-3-flash": "2025-12-17", "gpt-5.4-mini": "2026-03-17", "gpt-5.4-nano": "2026-03-17",
    "deepseek-v4-flash": "2026-04-23",
    "qwen-2.5-72b": "2024-09-18", "llama-3.3-70b": "2024-12-06", "mistral-small-3": "2025-01-30",
    "gemma-3-27b": "2025-03-12", "qwen3-235b": "2025-07-21", "gpt-oss-120b": "2025-08-05",
    "gemma-4-31b": "2026-04-02", "gemma-4-26b": "2026-04-03", "glm-5.3-flash": "2026-08-26",
}


def main():
    rel = pd.read_csv(REPO / "output/sidecar/price_over_time_20261212/models.csv")
    rel = rel[["model", "release_date", "mean_task_f1", "cost_standard"]].assign(source="release tasks46", failed=0)
    old = pd.read_csv(OUT / "scores.csv")
    assert (old.n == N_ITEMS).all() and set(old.model) <= set(DATES)
    old["cost_standard"] = old.cost_usd_run / N_ITEMS * 1000 * old.route.map({"sync": 1, "batch": 2})
    old["release_date"] = old.model.map(DATES)
    old = old[["model", "release_date", "mean_task_f1", "cost_standard", "failed"]].assign(source="run 2026-12-12")
    m = pd.concat([old, rel]).sort_values(["release_date", "cost_standard"]).reset_index(drop=True)
    assert m.model.is_unique
    m.to_csv(OUT / "models_all.csv", index=False)
    # The price lines use the maker's own API or DeepInfra. The two models run on the cheapest listed
    # host (Chutes, Wafer) cost about a third of their maker's price there and are left out of the lines.
    m = m[~m.model.isin(DISCOUNT_HOST)].reset_index(drop=True)

    steps, summary = [], []
    for thr in THRESHOLDS:
        ok = m[m.mean_task_f1 >= thr]
        best, rows = None, []
        for _, r in ok.iterrows():
            if best is None or r.cost_standard < best:
                best = r.cost_standard
                rows.append(dict(threshold=thr, date=r.release_date, model=r.model,
                                 mean_task_f1=r.mean_task_f1, cost_per_1k=r.cost_standard))
        steps += rows
        a, b = rows[0], rows[-1]
        years = (pd.Timestamp(b["date"]) - pd.Timestamp(a["date"])).days / 365.25
        fold = a["cost_per_1k"] / b["cost_per_1k"]
        summary.append(dict(threshold=thr, n_models_reaching=len(ok), first_date=a["date"], first_model=a["model"],
                            first_cost=a["cost_per_1k"], last_date=b["date"], last_model=b["model"],
                            last_cost=b["cost_per_1k"], fold_decline=fold, years=years,
                            fold_per_year=fold ** (1 / years)))
    pd.DataFrame(steps).assign(end_date=END_DATE).to_csv(OUT / "frontier.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)

    # Best mean F1 available at each date: at any price, and under each price cap.
    q = []
    for label, cap in [("Any price", None)] + [(f"Under ${c:.2f} per 1,000 texts", c) for c in PRICE_CAPS]:
        pool = m if cap is None else m[m.cost_standard <= cap]
        best = None
        for _, r in pool.iterrows():
            if best is None or r.mean_task_f1 > best:
                best = r.mean_task_f1
                q.append(dict(series=label, date=r.release_date, model=r.model, mean_task_f1=r.mean_task_f1,
                              cost_per_1k=r.cost_standard))
    pd.DataFrame(q).assign(end_date=END_DATE).to_csv(OUT / "best_quality.csv", index=False)

    # Price of GPT-4o-level quality: cheapest model whose mean F1 is at most MARGIN below GPT-4o's.
    # pairs_vs_gpt4o.csv (score_price_history.py) has the paired item-bootstrap interval of each difference.
    pairs = pd.read_csv(OUT / "pairs_vs_gpt4o.csv").set_index("model")
    ref = m.set_index("model").mean_task_f1[REFERENCE]
    ok = m[(m.mean_task_f1 >= ref - MARGIN) & (m.release_date >= m.set_index("model").release_date[REFERENCE])]
    best, g = None, []
    for _, r in ok.iterrows():
        if best is None or r.cost_standard < best:
            best = r.cost_standard
            lo, hi = (0.0, 0.0) if r.model == REFERENCE else pairs.loc[r.model, ["item_ci_low", "item_ci_high"]]
            assert hi >= 0  # no model on the line is significantly below GPT-4o
            g.append(dict(date=r.release_date, model=r.model, mean_task_f1=r.mean_task_f1, cost_per_1k=r.cost_standard,
                          diff_vs_gpt4o=r.mean_task_f1 - ref, diff_ci_low=lo, diff_ci_high=hi))
    g = pd.DataFrame(g).assign(end_date=END_DATE)
    g.to_csv(OUT / "gpt4o_level_price.csv", index=False)
    better = pairs[pairs.item_ci_low > 0].index.tolist()
    print(g.to_string(index=False))
    print("significantly above GPT-4o:", better, "of", len(pairs))

    pd.set_option("display.width", 200)
    print(m.to_string(index=False))
    print(pd.DataFrame(steps).to_string(index=False))
    print(s.to_string(index=False))
    print(pd.DataFrame(q).to_string(index=False))


if __name__ == "__main__":
    main()
