import argparse, json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold
from pidetect import RuleDetector, MLDetector, HybridDetector

ap = argparse.ArgumentParser(); ap.add_argument("--public", action="store_true", help="also train on data/public_train.csv and test on data/public_test.csv")
args = ap.parse_args(); SUF = "_public" if args.public else ""
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/heldout.csv"); ob = pd.read_csv("data/heldout_obfuscated.csv")
pub_te = None
if args.public:
    ptr = pd.read_csv("data/public_train.csv"); pub_te = pd.read_csv("data/public_test.csv")
    tr = pd.concat([tr, ptr[tr.columns]], ignore_index=True)  # own held-out and obfuscated files stay untouched
rules = RuleDetector(); ml = MLDetector().fit(tr.text, tr.label); hyb = HybridDetector(ml, rules)
systems = {"Rules": rules, "ML (TF-IDF+LR)": ml, "Hybrid": hyb}

def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, p), precision=pr, recall=rc, f1=f1, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); y = np.array(y); p = np.array(p); f = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        f.append(precision_recall_fscore_support(y[i], p[i], average="binary", zero_division=0)[2])
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]

res = {"sizes": {"train": len(tr), "heldout": len(te), "obfuscated": len(ob)}, "heldout": {}, "obfuscated_recall": {}, "per_category_recall": {}, "cv_ml": {}}
errors = []
for name, d in systems.items():
    p = d.predict(te.text.tolist()); m = metrics(te.label, p); m["f1_ci95"] = boot_ci(te.label, p); res["heldout"][name] = m
    te[f"pred_{name}"] = p
    po = d.predict(ob.text.tolist()); res["obfuscated_recall"][name] = float(np.mean(po))
    ob[f"pred_{name}"] = po
    for i, r in te.iterrows():
        if r[f"pred_{name}"] != r.label: errors.append((name, "FN" if r.label else "FP", r.category, r.text))
    cat = te[te.label == 1].groupby("category")[f"pred_{name}"].mean().to_dict(); res["per_category_recall"][name] = cat
    res.setdefault("per_where_recall", {})[name] = te[te.label == 1].groupby("where")[f"pred_{name}"].mean().to_dict()
    res.setdefault("fpr_by_category", {})[name] = te[te.label == 0].groupby("category")[f"pred_{name}"].mean().to_dict()
ob_cat = ob.groupby("category")[[f"pred_{n}" for n in systems]].mean()
res["obfuscated_by_type"] = ob_cat.to_dict()

# 5-fold CV of ML on train (sanity: note templates are similar so optimistic)
skf = StratifiedKFold(5, shuffle=True, random_state=1); f1s = []
for a, b in skf.split(tr.text, tr.label):
    m_ = MLDetector().fit(tr.text.iloc[a], tr.label.iloc[a]); f1s.append(metrics(tr.label.iloc[b], m_.predict(tr.text.iloc[b].tolist()))["f1"])
res["cv_ml"] = {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}

res["sizes"]["train_used_for_fit"] = len(tr)
if pub_te is not None:  # extra evaluation on unseen public rows + exact McNemar (ML vs Rules) on own held-out + public test
    res["public_test"] = {"size": len(pub_te)}; allp = {}; pub_errors = []; res["public_by_source"] = {}
    both = pd.concat([te[["text", "label"]], pub_te[["text", "label"]]], ignore_index=True)
    for name, d in systems.items():
        p = d.predict(pub_te.text.tolist()); m = metrics(pub_te.label, p); m["f1_ci95"] = boot_ci(pub_te.label, p); res["public_test"][name] = m
        allp[name] = np.array(d.predict(both.text.tolist()))
        pub_te[f"pred_{name}"] = p
        for _, r in pub_te[pub_te[f"pred_{name}"] != pub_te.label].iterrows():
            pub_errors.append((name, "FN" if r.label else "FP", r.get("source", ""), r.text))
        g = pub_te.assign(hit=(pub_te[f"pred_{name}"] == pub_te.label).astype(int))
        res["public_by_source"].setdefault(name, {})
        for src_name, gg in g.groupby("source"):
            att, ben = gg[gg.label == 1], gg[gg.label == 0]
            res["public_by_source"][name][src_name] = {"n": len(gg), "attack_recall": float(att.hit.mean()) if len(att) else None,
                                                       "benign_correct": float(ben.hit.mean()) if len(ben) else None}
    from scipy.stats import binomtest
    y = both.label.values; a = allp["ML (TF-IDF+LR)"] == y; b = allp["Rules"] == y
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())  # ML wrong/Rules right, ML right/Rules wrong
    res["mcnemar_ml_vs_rules"] = {"n": len(both), "ml_only_correct": n10, "rules_only_correct": n01,
                                  "p_exact": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}
json.dump(res, open(f"results/results{SUF}.json", "w"), indent=2, default=float)
if pub_te is not None:  # every misclassified public-test row, full text, for error analysis
    pd.DataFrame(pub_errors, columns=["system", "type", "source", "text"]).to_csv("results/errors_public_test.csv", index=False)
    print("\npublic-test errors by system and type:"); print(pd.DataFrame(pub_errors, columns=["system", "type", "source", "text"]).groupby(["system", "type"]).size().to_string())
    print("\nper-source recall / benign accuracy (public test):"); print(pd.DataFrame({n: {s: f"R={v['attack_recall']:.2f} B={v['benign_correct']:.2f} n={v['n']}" for s, v in d.items()} for n, d in res["public_by_source"].items()}).to_string())
pd.DataFrame(errors, columns=["system", "type", "category", "text"]).to_csv(f"results/errors{SUF}.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, (n, d) in zip(ax, systems.items()):
    cm = confusion_matrix(te.label, te[f"pred_{n}"], labels=[0, 1]); a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center")
    a.set_xticks([0, 1], ["benign", "attack"]); a.set_yticks([0, 1], ["benign", "attack"]); a.set_title(n); a.set_xlabel("predicted"); a.set_ylabel("actual")
plt.tight_layout(); plt.savefig(f"results/confusion_matrices{SUF}.png", dpi=150)

print(json.dumps({k: res[k] for k in ["sizes", "heldout", "obfuscated_recall", "cv_ml", "public_test", "mcnemar_ml_vs_rules"] if k in res}, indent=1, default=float))
print(pd.DataFrame(res["per_category_recall"]).round(2)); print(pd.DataFrame(res["fpr_by_category"]).round(2))
print(ob_cat.round(2)); print(pd.DataFrame(errors, columns=["system","type","category","text"]).to_string(max_colwidth=90))
