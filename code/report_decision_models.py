"""Numbers and figure data for the decision-model report.

Reads the scored decision-model run (score_decision_models.py) and the
46-task release, restricts every model to the tasks that all 14 decision
models could answer (the common subset), and writes report_data.json and
the CSVs that render_decision_model_figures.R draws from.

Run from the repository root:
  python3 code/report_decision_models.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "output/sidecar/decision_models_20261211"
OUT = RUN / "report"
RELEASE = ROOT / "output/sidecar/release_20261119_tasks46"

LABELS = {
    "pplx-decider-v1.3": "Perplexity Decider v1.3", "liquid-d1.3-ultra": "Liquid D1.3 Ultra",
    "gemini-decision-1": "Gemini Decision 1", "mammoth-1": "Mammoth 1", "bison-1": "Bison 1",
    "microsoft-decision-1.1": "Microsoft Decision 1.1", "heygen-decision-1": "HeyGen Decision 1",
    "jev-1.14": "Jev 1.14", "clef": "Clef", "gpt-6-luna-decisions": "GPT-6 Luna Decisions",
    "solar-decide": "Solar Decide", "drex-v2.0": "Drex v2.0", "clef-flash": "Clef Flash",
}
# Kev 4B is left out of the report: its mean F1 (0.51) is far below every other model and it
# could not code three tasks that every other decision model could.
# Decider v1.3 replaces v1.2 (one current model per maker); v1.2 stays in the scored run.
DROPPED = {"kev-4b", "pplx-decider-v1.2"}
# API models run for this page only (score_decision_models.NEW_API); batch price is half the standard price.
NEW_API_LABELS = {"gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
# OpenRouter lists Decider v1.3 only as a free endpoint; its cost is shown at v1.2's price
# ($0.02 per million input tokens), which is what v1.2 costs today.
PRICED_AS = {"pplx-decider-v1.3": 0.02}


def main():
    OUT.mkdir(exist_ok=True)
    f1 = pd.read_csv(RUN / "task_f1.csv")
    f1 = f1[~f1.model.isin(DROPPED)]
    meta = pd.DataFrame(json.loads((RELEASE / "preview/llm-benchmark/figures/figure-data.json").read_text())["task_metadata"])
    meta = meta[["task", "paper_family", "complexity", "effective_labels", "labels", "label_kind"]]
    meta["n_labels"] = meta["labels"].str.len()
    release_models = pd.read_csv(RELEASE / "models.csv")
    kinds = dict(zip(release_models.model, release_models.kind)) if "kind" in release_models else {}
    fig_models = json.loads((RELEASE / "preview/llm-benchmark/figures/figure-data.json").read_text())["models"]
    info = {m["model"]: dict(label=m["short_label"], kind=m["kind"], tier=m["hardware_tier"]) for m in fig_models}
    for m, lab in LABELS.items():
        info[m] = dict(label=lab, kind="Decision", tier="api")
    for m, lab in NEW_API_LABELS.items():
        info[m] = dict(label=lab, kind="API", tier="api")
    assert set(f1.model) == set(info), set(f1.model) ^ set(info)

    excluded = sorted(f1.loc[~f1.eligible, "task"].unique())
    common = sorted(set(f1.task) - set(excluded))
    f = f1[f1.task.isin(common)].merge(meta, on="task")
    f["kind"] = f.model.map(lambda m: info[m]["kind"])
    wide = f.pivot(index="task", columns="model", values="headline_f1")
    dec = [m for m in wide if info[m]["kind"] == "Decision"]
    api = [m for m in wide if info[m]["kind"] == "API"]
    gen = [m for m in wide if info[m]["kind"] != "Decision"]

    costs = pd.read_csv(RUN / "common_subset.csv")[["model", "cost_per_1k_items"]]
    for m, usd_per_m in PRICED_AS.items():
        p = pd.concat([pd.read_csv(RUN / m / s / "predictions.csv", low_memory=False) for s in ("pilot", "remainder")])
        costs.loc[costs.model == m, "cost_per_1k_items"] = p.input_tokens.sum() * usd_per_m / 1e6 / len(p) * 1000
    overall = wide.mean().rename("mean_f1").to_frame().join(costs.set_index("model"))
    # cost_per_1k_items is what was billed: batch prices for the API models that ran through a batch
    # endpoint (all but DeepSeek V4.1 Flash), normal prices for DeepSeek and the decision models,
    # which have no batch endpoint. cost_standard is the price without the batch discount, as on the
    # main page's cost figure.
    fig = json.loads((RELEASE / "preview/llm-benchmark/figures/figure-data.json").read_text())
    std = {r["model"]: r["cost_per_1k_items"] for r in fig["featured_figures"][1]["data"]}
    overall["cost_batch"] = overall["cost_per_1k_items"]
    std.update({m: 2 * overall.loc[m, "cost_per_1k_items"] for m in NEW_API_LABELS})
    overall["cost_standard"] = [std.get(m, c) if info[m]["kind"] == "API" else c
                                for m, c in zip(overall.index, overall["cost_per_1k_items"])]
    assert overall.loc[[m for m in overall.index if info[m]["kind"] == "API"], "cost_standard"].notna().all()
    overall["label"] = [info[m]["label"] for m in overall.index]
    overall["kind"] = [info[m]["kind"] for m in overall.index]
    overall["tier"] = [info[m]["tier"] for m in overall.index]
    overall = overall.sort_values("mean_f1", ascending=False)
    overall["rank"] = range(1, len(overall) + 1)
    overall.to_csv(OUT / "overall.csv")

    # Fixed pairs against the top API model and the two cheapest API models.
    pairs = []
    for ref in ["gemini-4-argon", "gpt-6-luna", "claude-haiku-5.5", "deepseek-v4.1-flash-1017"]:
        for m in dec:
            d = wide[m] - wide[ref]
            pairs.append(dict(model=m, reference=ref, mean_diff=d.mean(), tasks_match_or_beat=int((d >= 0).sum()),
                              n_tasks=len(d)))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "pairs.csv", index=False)

    # Per task: median decision model minus median generative model.
    task_gap = pd.DataFrame({"decision_median": wide[dec].median(axis=1), "generative_median": wide[gen].median(axis=1),
                             "api_median": wide[api].median(axis=1)})
    task_gap["gap"] = task_gap.decision_median - task_gap.generative_median
    task_gap = task_gap.join(meta.set_index("task"))

    # Rare yes on single-label yes/no tasks: gold share and predicted share.
    preds = pd.concat([pd.read_csv(RUN / m / s / "predictions.csv", dtype={"item_id": str}, low_memory=False)
                       for m in dec for s in ("pilot", "remainder")])
    import sys
    sys.path.insert(0, str(ROOT / "experiments/task_ext_20261114"))
    import score_api
    import score_decision_models as sdm
    rel_preds, _ = score_api.load_predictions(partial=True)
    new_preds, _ = sdm.load_new_api({t: None for t in meta.task})
    allp = pd.concat([rel_preds, new_preds, preds], ignore_index=True)
    rows = []
    for task, r in task_gap[task_gap.label_kind == "binary"].iterrows():
        sub = allp[allp.task == task]
        field = [c[3:] for c in sub.columns if c.startswith("gt_") and sub[c].notna().any()][0]
        gold = pd.to_numeric(sub.groupby("item_id")["gt_" + field].first(), errors="coerce").mean()
        share = sub.groupby("model")["pred_" + field].apply(lambda s: pd.to_numeric(s, errors="coerce").fillna(0).mean())
        rows.append(dict(task=task, gold_yes=gold, decision_pred_yes=share[share.index.isin(dec)].median(),
                         generative_pred_yes=share[share.index.isin(gen)].median(), gap=r.gap))
    rare = pd.DataFrame(rows).sort_values("gold_yes")
    rare.to_csv(OUT / "binary_yes_rates.csv", index=False)
    task_gap.drop(columns="labels").to_csv(OUT / "task_gap.csv")

    by = []
    for col in ["paper_family", "complexity"]:
        for g, sub in f.groupby(col):
            means = sub.groupby("model").headline_f1.mean()
            by.append(dict(split=col, group=g, n_tasks=sub.task.nunique(),
                           decision_median=means[dec].median(), decision_best=means[dec].max(),
                           decision_best_model=info[means[dec].idxmax()]["label"],
                           generative_median=means[gen].median(), api_median=means[api].median(),
                           api_best=means[api].max(), api_best_model=info[means[api].idxmax()]["label"]))
    by = pd.DataFrame(by)
    by.to_csv(OUT / "by_group.csv", index=False)
    by_model = f.groupby(["paper_family", "model"]).headline_f1.mean().rename("f1").reset_index()
    by_model["kind"] = by_model.model.map(lambda m: info[m]["kind"])
    by_model["label"] = by_model.model.map(lambda m: info[m]["label"])
    by_model.to_csv(OUT / "by_family_model.csv", index=False)

    # Correlation of the per-task gap with labels in practice and with the gold yes share.
    corr_labels = np.corrcoef(np.log(task_gap.effective_labels), task_gap.gap)[0, 1]
    corr_rare = np.corrcoef(rare.gold_yes, rare.gap)[0, 1]
    elig = pd.read_csv(RUN / "summary.csv")
    elig = elig[~elig.model.isin(DROPPED)]
    data = dict(common_tasks=len(common), excluded_tasks=excluded, n_decision=len(dec), n_api=len(api),
                n_generative=len(gen), corr_gap_log_effective_labels=corr_labels, corr_gap_gold_yes_binary=corr_rare,
                own_task_sets=elig[["model", "tasks", "mean_task_f1", "rank", "of"]].to_dict("records"))
    (OUT / "report_data.json").write_text(json.dumps(data, indent=2, default=float) + "\n")
    pd.set_option("display.width", 220)
    print(overall.round(3).to_string())
    print(pairs[pairs.model.isin(["pplx-decider-v1.3", "liquid-d1.3-ultra", "gemini-decision-1", "jev-1.14"])].round(3).to_string())
    print(by.round(3).to_string())
    print(rare.round(3).to_string())
    print(task_gap.groupby("complexity").gap.agg(["mean", "median", "count"]).round(3))
    print(json.dumps({k: v for k, v in data.items() if k != "own_task_sets"}, indent=1, default=float))


if __name__ == "__main__":
    main()
