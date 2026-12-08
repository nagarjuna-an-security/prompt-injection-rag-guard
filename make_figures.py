"""Figures for Chapter 4. Run from the project folder:  python3 make_figures.py
Reads results/cross_source.json and results/results_public.json (no retraining), writes PNGs to results/."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SYS = ["Rules", "ML (TF-IDF+LR)", "Hybrid"]
COL = {"Rules": "#9aa5b1", "ML (TF-IDF+LR)": "#1f6feb", "Hybrid": "#e8912d"}


# Figure 4.1: confusion matrices (counts from results_public.json): top row own held-out, bottom row public test
R = json.load(open("results/results_public.json"))
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for row, (key, label) in enumerate([("heldout", "Own held-out set (n=52)"), ("public_test", "Public test set (n=280)")]):
    for col, s in enumerate(SYS):
        m = R[key][s]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        a = axes[row][col]
        a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for (i, j), v in np.ndenumerate(cm):
            a.text(j, i, int(v), ha="center", va="center", fontsize=12, color="white" if v > cm.max() * 0.6 else "black")
        a.set_xticks([0, 1]); a.set_xticklabels(["benign", "attack"], fontsize=8)
        a.set_yticks([0, 1]); a.set_yticklabels(["benign", "attack"], fontsize=8)
        a.set_title(s if row == 0 else "", fontsize=9)
        a.set_xlabel("predicted", fontsize=8)
        a.set_ylabel(f"{label}\nactual" if col == 0 else "actual", fontsize=8)
plt.tight_layout(); plt.savefig("results/fig4_1_confusion_matrices.png", dpi=200); plt.close()

# Figure 4.2: leave-one-source-out F1 with 95% CI, own held-out F1 shown as a marker
cs = json.load(open("results/cross_source.json"))
srcs = list(cs.keys())
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.26
for i, s in enumerate(SYS):
    f1 = [cs[src][s]["f1"] for src in srcs]
    lo = [cs[src][s]["f1"] - cs[src][s]["f1_ci95"][0] for src in srcs]
    hi = [cs[src][s]["f1_ci95"][1] - cs[src][s]["f1"] for src in srcs]
    x = np.arange(len(srcs)) + (i - 1) * w
    ax.bar(x, f1, w, yerr=[lo, hi], capsize=3, label=s, color=COL[s])
    for xi, v in zip(x, f1):
        ax.text(xi, 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="white" if s != "Rules" else "black")
ax.set_xticks(np.arange(len(srcs)))
ax.set_xticklabels([s.replace("/", "/\n") for s in srcs], fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 on unseen source")

ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("results/fig4_2_cross_source_f1.png", dpi=200); plt.close()

# Figure 4.3: recall by attack category (own held-out set)
r = json.load(open("results/results_public.json"))["per_category_recall"]
cats = list(r["Rules"].keys())
n = {"delimiter_spoof": 4, "indirect_injection": 6, "instruction_override": 8, "prompt_exfiltration": 6, "role_hijack": 6}
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, s in enumerate(SYS):
    ax.bar(np.arange(len(cats)) + (i - 1) * w, [r[s][c] for c in cats], w, label=s, color=COL[s])
ax.set_xticks(np.arange(len(cats)))
ax.set_xticklabels([f"{c.replace('_', ' ')}\n(n={n.get(c, '?')})" for c in cats], fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel("Recall")

ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.18), frameon=False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("results/fig4_3_category_recall.png", dpi=200); plt.close()

# Figure 3.2: class composition of every data set (counts read from the CSV files)
import os, csv
from collections import Counter
def counts(path, srcfield=None):
    c = Counter()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f): c[(r.get(srcfield) if srcfield else "own", int(r["label"]))] += 1
    return c
if os.path.exists("data/public_train.csv") and os.path.exists("data/public_test.csv"):
    pub = counts("data/public_train.csv", "source") + counts("data/public_test.csv", "source")
    own = counts("data/train.csv") + counts("data/heldout.csv") + counts("data/heldout_obfuscated.csv")
    labels = ["Own data\n(self-authored)"] + [k.replace("/", "/\n") for k in sorted({k[0] for k in pub})]
    keys = [("own", own)] + [(k, pub) for k in sorted({k[0] for k in pub})]
    ben = [c[(k, 0)] for k, c in keys]; att = [c[(k, 1)] for k, c in keys]
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(len(labels))
    ax.bar(x, ben, 0.55, label="Benign", color="#9aa5b1"); ax.bar(x, att, 0.55, bottom=ben, label="Attack", color="#c0392b")
    for xi, b, a in zip(x, ben, att):
        ax.text(xi, b / 2, str(b), ha="center", va="center", fontsize=9); ax.text(xi, b + a / 2, str(a), ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("Rows")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig("results/fig3_2_data_composition.png", dpi=200); plt.close()
else:
    print("public CSVs not found: run data/fetch_public.py first to draw Figure 3.2")

# Figure 4.4: ML attack recall when the source was seen in training versus held out entirely
seen = {s: R["public_by_source"]["ML (TF-IDF+LR)"][s]["attack_recall"] for s in cs}
held = {s: cs[s]["ML (TF-IDF+LR)"]["recall"] for s in cs}
fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(len(cs)); w2 = 0.34
b1 = ax.bar(x - w2 / 2, [seen[s] for s in cs], w2, label="Source seen in training", color="#1f6feb")
b2 = ax.bar(x + w2 / 2, [held[s] for s in cs], w2, label="Source held out", color="#c0392b")
for bars in (b1, b2):
    for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([s.replace("/", "/\n") for s in cs], fontsize=8); ax.set_ylim(0, 1.12); ax.set_ylabel("ML attack recall")
ax.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("results/fig4_4_seen_vs_heldout_recall.png", dpi=200); plt.close()

print("wrote figures 3.2 and 4.1 to 4.4 in results/")
