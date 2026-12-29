# Run from the repository root: python3 code/check_decision_calibration.py
"""Calibration and agreement of the decision models on the common tasks.
Each question is one coded field of one text, so a multi-label task contributes one question per label.
1. Calibration: does a stated top probability of p mean the code is correct a share p of the time?
   Expected calibration error (ECE) = mean absolute gap between stated probability and share correct,
   over ten equal-width probability bins, weighted by the number of questions in each bin.
2. Agreement: how often do all decision models give the same code, and how accurate is that code?
Writes report/calibration.csv (per model), report/calibration_bins.csv (per model and bin) and
report/agreement.json.
"""
import json, glob
import numpy as np, pandas as pd

D = "output/sidecar/decision_models_20261211/"
REP = json.load(open(D + "report/report_data.json"))
EXCL = set(REP["excluded_tasks"])
DROPPED = {"kev-4b", "pplx-decider-v1.2"}

rows = []
for mdir in sorted(glob.glob(D + "*/remainder/predictions.csv")):
    model = mdir.split("/")[-3]
    if model in DROPPED:
        continue
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(D + model + "/*/predictions.csv")],
                  ignore_index=True).drop_duplicates(["task", "item_id"], keep="last")
    d = d[~d.task.isin(EXCL) & d.probabilities.notna()]
    for r in d.itertuples(index=False):
        for fld, p in json.loads(r.probabilities).items():
            gold = getattr(r, "gt_" + fld, None)
            if not p or gold is None or pd.isna(gold):
                continue
            top = max(p, key=p.get)
            rows.append((model, r.task, r.item_id, fld, top, max(p.values()),
                         int(top == str(gold).removesuffix(".0"))))
x = pd.DataFrame(rows, columns=["model", "task", "item_id", "field", "top", "conf", "correct"])
assert x.model.nunique() == 13 and x.task.nunique() == REP["common_tasks"], (x.model.nunique(), x.task.nunique())

x["bin"] = pd.cut(x.conf, np.linspace(0, 1, 11), include_lowest=True)
bins = x.groupby(["model", "bin"], observed=True).agg(stated=("conf", "mean"), correct=("correct", "mean"),
                                                      n=("correct", "size")).reset_index()
bins["bin"] = bins["bin"].astype(str)
ece = bins.assign(w=lambda b: b.n * (b.stated - b.correct).abs()).groupby("model").apply(
    lambda b: b.w.sum() / b.n.sum(), include_groups=False).rename("ece")
top = x[x.conf > 0.99].groupby("model").agg(correct_above_099=("correct", "mean"), share_above_099=("correct", "size"))
top["share_above_099"] /= x.groupby("model").size()
cal = pd.concat([ece, top, x.groupby("model").conf.mean().rename("mean_stated"),
                 x.groupby("model").correct.mean().rename("accuracy")], axis=1).sort_values("ece")
cal.to_csv(D + "report/calibration.csv"); bins.to_csv(D + "report/calibration_bins.csv", index=False)

key = ["task", "item_id", "field"]
codes = x.pivot_table(index=key, columns="model", values="top", aggfunc="first").dropna()
right = x.pivot_table(index=key, columns="model", values="correct", aggfunc="first").loc[codes.index]
same = codes.nunique(axis=1) == 1
majority_right = right.mean(axis=1) > 0.5
agree = dict(questions=len(codes), share_unanimous=same.mean(), unanimous_correct=right[same].iloc[:, 0].mean(),
             pplx_correct_unanimous=right.loc[same, "pplx-decider-v1.3"].mean(),
             pplx_correct_not_unanimous=right.loc[~same, "pplx-decider-v1.3"].mean(),
             pplx_correct_all=right["pplx-decider-v1.3"].mean())
(open(D + "report/agreement.json", "w")).write(json.dumps(agree, indent=1) + "\n")
print(cal.round(3).to_string()); print(json.dumps(agree, indent=1))
