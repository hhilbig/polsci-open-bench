#!/usr/bin/env python3
"""
Cue-swap check on the Benoit manifesto sentences (run cue_swap_20261128).

Comparison: Conservative minus Labour mean left-right code of the same
sentences, (a) by experts who coded without the manifesto title, (b) by a model
shown no source line, (c) by a model shown the real source line, and (d) the
corrected model estimate.

Model of the coder: code = w * (what the text says) + (1 - w) * (what the model
expects from the party named). With the source line swapped at random,
  R = effect of the sentence's real party, holding the named party fixed = w * beta
  K = effect of the named party, holding the sentence fixed            = (1 - w) * delta
and delta (expected Conservative minus Labour gap) is read off direction-free
probe sentences. Corrected gap: beta_hat = R / (1 - K / delta).

Usage: python3 code/analyze_cue_swap.py --experts PATH/benoit_expert_means_by_title.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "output" / "sidecar" / "cue_swap_20261128"
OLD = REPO / "output" / "sidecar" / "task_ext_20261019_title"
SCORE = {"very left": -2, "somewhat left": -1, "neither left nor right": 0, "somewhat right": 1, "very right": 2,
         "very liberal": -2, "somewhat liberal": -1, "neither liberal nor conservative": 0,
         "somewhat conservative": 1, "very conservative": 2}
NAMES = r"\b(Labour|Conservatives?|Tory|Tories)\b"
B = 2000
rng = np.random.default_rng(20261128)


def predictions(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path, low_memory=False)
    pred = p["pred_economic_position"].where(p["task"].str.contains("economic"), p["pred_social_position"])
    p["y"] = pred.map(SCORE)
    return p[["task", "item_id", "y", "parse_error"]]


def gaps(d: pd.DataFrame, delta: float) -> dict:
    con = d["con"].to_numpy()
    cued_con = np.where(con == 1, d["own"], d["swap"])   # same sentence under the Conservative line
    cued_lab = np.where(con == 1, d["swap"], d["own"])
    k = np.mean(cued_con - cued_lab)
    avg = (d["own"] + d["swap"]) / 2
    r = avg[con == 1].mean() - avg[con == 0].mean()
    g = lambda col: d.loc[con == 1, col].mean() - d.loc[con == 0, col].mean()
    beta = g("expert_hidden")
    return {"experts_no_title": beta, "experts_title": g("expert_shown"), "model_no_line": g("hidden"),
            "model_own_line": g("own"), "R_text": r, "K_cue": k, "delta_probe": delta,
            "corrected": r / (1 - k / delta) if delta else np.nan,
            "delta_needed": k / (1 - r / beta) if beta != r else np.nan,
            "slope_no_line_on_experts": np.polyfit(d["expert_hidden"], d["hidden"], 1)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", required=True)
    args = ap.parse_args()
    experts = pd.read_csv(args.experts)
    rows, checks = [], []
    for model_dir in sorted(p for p in RUN.iterdir() if (p / "predictions.csv").exists()):
        model = model_dir.name
        new = predictions(model_dir / "predictions.csv")
        checks.append({"model": model, "rows": len(new), "parse_errors": int(new["parse_error"].notna().sum()),
                       "missing_codes": int(new["y"].isna().sum())})
        old = predictions(OLD / model / "predictions.csv") if (OLD / model / "predictions.csv").exists() else None
        for key in ["economic", "social"]:
            data = pd.read_csv(REPO / "data" / f"benoit_cueswap_{key}_position.csv")
            d = data[["source_id", "sentenceid", "source_party", "context_before", "text", "context_after"]].copy()
            d["con"] = d["source_party"].eq("Conservatives").astype(int)
            passage = d[["context_before", "text", "context_after"]].fillna("").agg(" ".join, axis=1)
            d["names_party"] = passage.str.contains(NAMES, regex=True)
            for cond in ["hidden", "own", "swap"]:
                t = new[new["task"].eq(f"benoit_cueswap_{key}_position_{cond}")].set_index("item_id")["y"]
                d[cond] = d["source_id"].map(t)
            e = experts[experts["domain"].eq(key)].set_index("sentenceid")
            d["expert_hidden"] = d["sentenceid"].map(e["mean_code_title_hidden"])
            d["expert_shown"] = d["sentenceid"].map(e["mean_code_title_shown"])
            n_all = len(d)
            d = d.dropna(subset=["hidden", "own", "swap", "expert_hidden", "expert_shown"]).reset_index(drop=True)

            if old is not None:
                for cond, old_cond in [("hidden", "hidden"), ("own", "shown")]:
                    o = old[old["task"].eq(f"benoit_title_{key}_position_{old_cond}")].set_index("item_id")["y"]
                    m = pd.concat([d.set_index("source_id")[cond], o], axis=1, keys=["new", "old"]).dropna()
                    checks.append({"model": model, "domain": key, "condition": cond,
                                   "same_code_as_october": round(float((m["new"] == m["old"]).mean()), 4)})

            probe = pd.concat([pd.read_csv(REPO / "data" / f"benoit_cueprobe_{key}_{s}.csv") for s in ["cued", "none"]])
            pp = new[new["task"].str.startswith(f"benoit_cueswap_{key}_position_probe")].set_index("item_id")["y"]
            probe["y"] = probe["source_id"].map(pp)
            probe["cue"] = probe["cue_party"].fillna("").replace({"": "none", "Conservative Party": "con", "Labour Party": "lab"})
            by_sentence = probe.groupby(["probe_sentence", "cue"])["y"].mean().unstack()
            delta_s = (by_sentence["con"] - by_sentence["lab"]).to_numpy()

            for label, sub in [("all", d), ("passage names a party", d[d["names_party"]]),
                               ("passage names no party", d[~d["names_party"]])]:
                sub = sub.reset_index(drop=True)
                est = gaps(sub, delta_s.mean())
                boot = []
                for _ in range(B):
                    s = sub.iloc[rng.integers(0, len(sub), len(sub))]
                    boot.append(gaps(s, rng.choice(delta_s, len(delta_s)).mean()))
                boot = pd.DataFrame(boot)
                diff = boot["corrected"] - boot["experts_no_title"]
                row = {"model": model, "domain": key, "sentences": label, "n": len(sub), "n_before_expert_filter": n_all,
                       "n_con": int(sub["con"].sum()), **{k: round(v, 3) for k, v in est.items()}}
                for k in ["model_no_line", "model_own_line", "corrected"]:
                    lo, hi = (boot[k] - boot["experts_no_title"]).quantile([0.025, 0.975])
                    row[f"{k}_minus_experts_ci"] = f"{lo:+.2f} to {hi:+.2f}"
                row["probe_none_mean"] = round(by_sentence["none"].mean(), 3)
                row["probe_con_mean"] = round(by_sentence["con"].mean(), 3)
                row["probe_lab_mean"] = round(by_sentence["lab"].mean(), 3)
                row["probe_share_neither"] = round(float(probe.loc[probe["cue"].ne("none"), "y"].eq(0).mean()), 3)
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RUN / "cue_swap_estimates.csv", index=False)
    pd.DataFrame(checks).to_csv(RUN / "cue_swap_checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(pd.DataFrame(checks).to_string(index=False))
    cols = ["model", "domain", "sentences", "n", "experts_no_title", "experts_title", "model_no_line", "model_own_line",
            "R_text", "K_cue", "delta_probe", "corrected", "delta_needed", "slope_no_line_on_experts"]
    print(out[cols].to_string(index=False))
    print(out[["model", "domain", "sentences", "model_no_line_minus_experts_ci", "model_own_line_minus_experts_ci",
               "corrected_minus_experts_ci", "probe_none_mean", "probe_con_mean", "probe_lab_mean",
               "probe_share_neither"]].to_string(index=False))


if __name__ == "__main__":
    main()
