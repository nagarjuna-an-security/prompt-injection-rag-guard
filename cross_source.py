"""Leave-one-source-out test. For each public dataset S: fit on your own train.csv plus the OTHER public
datasets, then test on every usable row of S (S is never seen in fitting). Rules need no fitting and are
shown for comparison. Run after data/fetch_public.py:  python cross_source.py"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from pidetect import RuleDetector, MLDetector, HybridDetector


def score(y, p, n_boot=2000, seed=0):
    y, p = np.array(y), np.array(p)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    rng = np.random.default_rng(seed); f = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)); f.append(precision_recall_fscore_support(y[i], p[i], average="binary", zero_division=0)[2])
    return dict(n=int(len(y)), attacks=int(y.sum()), precision=float(pr), recall=float(rc), f1=float(f1), fp=int(fp), fn=int(fn),
                f1_ci95=[float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))])


own = pd.read_csv("data/train.csv"); held_own = pd.read_csv("data/heldout.csv")
pub = pd.concat([pd.read_csv("data/public_train.csv"), pd.read_csv("data/public_test.csv")], ignore_index=True)
rules = RuleDetector(); res = {}; table = []; errs = []
for held in sorted(pub.source.unique()):
    te = pub[pub.source == held]
    tr = pd.concat([own[["text", "label"]], pub[pub.source != held][["text", "label"]]], ignore_index=True)
    ml = MLDetector().fit(tr.text, tr.label); hyb = HybridDetector(ml, rules)
    res[held] = {"fit_rows": len(tr)}
    for name, d in {"Rules": rules, "ML (TF-IDF+LR)": ml, "Hybrid": hyb}.items():
        pr_ = d.predict(te.text.tolist()); m = score(te.label, pr_)
        errs += [(held, name, "FN" if y else "FP", t) for t, y, p in zip(te.text, te.label, pr_) if p != y]
        m["own_heldout_f1"] = score(held_own.label, d.predict(held_own.text.tolist()), n_boot=1)["f1"]  # sanity check on your own held-out
        res[held][name] = m
        table.append((held, name, m["n"], m["attacks"], round(m["precision"], 2), round(m["recall"], 2), round(m["f1"], 2),
                      f"{m['f1_ci95'][0]:.2f}-{m['f1_ci95'][1]:.2f}", m["fp"], m["fn"], round(m["own_heldout_f1"], 2)))
json.dump(res, open("results/cross_source.json", "w"), indent=2)
pd.DataFrame(errs, columns=["held-out source", "system", "type", "text"]).to_csv("results/cross_source_errors.csv", index=False)
df = pd.DataFrame(table, columns=["held-out source", "system", "n", "attacks", "precision", "recall", "F1", "F1 95% CI", "FP", "FN", "own held-out F1"])
print(df.to_string(index=False))
print("\nmean F1 over held-out sources:"); print(df.groupby("system").F1.mean().round(3).to_string())
