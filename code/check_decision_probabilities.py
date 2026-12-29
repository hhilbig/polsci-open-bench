# Run from the repository root: python3 code/check_decision_probabilities.py
"""Two checks on the probabilities decision models return (39 common tasks).
1. Confidence: are high-probability codes more often correct? (AUC of top probability for correctness)
2. Cutoff: on the 13 yes/no tasks, does a "yes" cutoff tuned on half the texts raise F1 on the other half?
"""
import json, glob
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

D = "output/sidecar/decision_models_20261211/"
# Tasks outside the common set, and models left out of the report, as report_decision_models.py set them.
REP = json.load(open(D + "report/report_data.json"))
EXCL = set(REP["excluded_tasks"])
DROPPED = {"kev-4b", "pplx-decider-v1.2"}
binary = set(pd.read_csv(D + "report/binary_yes_rates.csv").task)
rng = np.random.default_rng(20261211)

conf_rows, cut_rows = [], []
for mdir in sorted(glob.glob(D + "*/remainder/predictions.csv")):
    model = mdir.split("/")[-3]
    if model in DROPPED:
        continue
    parts = [pd.read_csv(f, low_memory=False) for f in glob.glob(D + model + "/*/predictions.csv")]
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["task", "item_id"], keep="last")
    d = d[~d.task.isin(EXCL) & d.probabilities.notna()]
    for task, g in d.groupby("task"):
        probs = [json.loads(p) for p in g.probabilities]
        fields = list(probs[0].keys())
        for fld in fields:
            gt = g.get("gt_" + fld)
            if gt is None or gt.isna().all():
                continue
            p = [pr.get(fld, {}) for pr in probs]
            ok = gt.notna().values & np.array([len(x) > 0 for x in p])
            gold = gt.astype(str).str.replace(r"\.0$", "", regex=True).values[ok]
            pd_ = [p[i] for i in np.where(ok)[0]]
            top = np.array([max(x, key=x.get) for x in pd_])
            conf = np.array([max(x.values()) for x in pd_])
            correct = (top == gold).astype(int)
            if 0 < correct.mean() < 1 and len(fields) == 1:
                conf_rows.append(dict(model=model, task=task, auc=roc_auc_score(correct, conf),
                                      acc_hi=correct[conf >= np.median(conf)].mean(),
                                      acc_lo=correct[conf < np.median(conf)].mean()))
            if task in binary and len(fields) == 1 and set(pd_[0]) <= {"0", "1"}:
                py = np.array([x.get("1", 0.0) for x in pd_])
                y = (gold == "1").astype(int)
                grid = np.arange(0.02, 0.99, 0.02)
                base, tuned = [], []
                for _ in range(50):
                    idx = rng.permutation(len(y)); a, b = idx[: len(y) // 2], idx[len(y) // 2:]
                    for tr, te in ((a, b), (b, a)):
                        f = [f1_score(y[tr], py[tr] >= c, pos_label=1, average="binary", zero_division=0) for c in grid]
                        c = grid[int(np.argmax(f))]
                        base.append(f1_score(y[te], py[te] >= 0.5, pos_label=1, average="binary", zero_division=0))
                        tuned.append(f1_score(y[te], py[te] >= c, pos_label=1, average="binary", zero_division=0))
                cut_rows.append(dict(model=model, task=task, n=len(y), base=np.mean(base), tuned=np.mean(tuned)))

conf = pd.DataFrame(conf_rows); cut = pd.DataFrame(cut_rows)
conf.to_csv(D + "report/prob_confidence.csv", index=False); cut.to_csv(D + "report/prob_cutoff.csv", index=False)
cm = conf.groupby("model")[["auc", "acc_hi", "acc_lo"]].mean().sort_values("auc")
print(cm.round(3)); print("tasks per model:", conf.groupby("model").size().min(), "-", conf.groupby("model").size().max())
cut["gain"] = cut.tuned - cut.base
print(cut.groupby("model")[["base", "tuned", "gain"]].mean().round(3))
print("binary tasks:", cut.task.nunique(), "median n:", cut.n.median())
print(cut.groupby("task").gain.median().sort_values().round(3))
