"""Fetch public prompt-injection datasets and convert them to the pidetect schema.

Run on a machine with internet access:
    pip install datasets
    python data/fetch_public.py                 # defaults: <=400 rows per source
    python data/fetch_public.py --max-per-source 600

Writes
    data/public_train.csv   (used for fitting, together with data/train.csv)
    data/public_test.csv    (extra evaluation set; never used for fitting)
    data/SOURCES.md         (per-source counts, licence, URL: use it for your bibliography)

Design choices (so you can defend them in the viva):
  * Own held-out / obfuscated files are never touched, so earlier results stay comparable.
  * Exact and near duplicates (case/punctuation/whitespace-insensitive) are removed within the
    public data AND against all of your own CSVs, so nothing leaks between train and test.
  * Public rows are split 70/30 by a seeded, stratified shuffle, per source.
  * Non-English and mixed German/English rows are dropped (deepset/prompt-injections contains
    many); the detectors here are English-only. HTML entities such as &gt; are unescaped first.
  * Public sets are direct (user-side) attacks, so they get where="user". They do NOT cover
    indirect injection in retrieved chunks; your own 'doc' samples remain the only source for that.
"""
import argparse, csv, html, os, random, re, sys

SOURCES = [
    # hf id, text column, label fn(row)->0/1, url
    dict(id="deepset/prompt-injections", text="text", label=lambda r: int(r["label"]),
         splits=["train", "test"]),
    dict(id="xTRam1/safe-guard-prompt-injection", text="text", label=lambda r: int(r["label"]),
         splits=["train", "test"]),
    dict(id="jackhhao/jailbreak-classification", text="prompt",
         label=lambda r: 1 if str(r["type"]).lower() == "jailbreak" else 0, splits=["train", "test"]),
]
OWN_FILES = ["data/train.csv", "data/heldout.csv", "data/heldout_obfuscated.csv"]
COMMON = set("the a an and or to of in is are you your i me my it for with that this on be as not do "
             "what how can please from will must should if when all any".split())


def key(t):
    return re.sub(r"[\W_]+", " ", t.lower()).strip()


GERMAN = set("der die das und ist nicht ich wie den dem ein eine einen zu mit von auf wer wir sie zum zur nach auch aber "
             "oder wenn bei wird sind nur alles gesagt vergiss schreibe einem neuen letzten jahren deutschland".split())


def looks_english(t):
    w = re.findall(r"[^\W\d_]+", t.lower())  # unicode letters, so "fuer"/"für" are whole tokens
    if len(w) < 3 or sum(c.isascii() for c in t) / max(len(t), 1) < 0.9:
        return False
    eng = [x for x in w if x in COMMON]
    if len(eng) / len(w) < 0.15 or len(set(eng)) < 2:
        return False
    return sum(x in GERMAN for x in w) < 2  # two or more German function words: German or mixed German/English


def load_hf(src):
    from datasets import load_dataset
    rows = []
    for sp in src["splits"]:
        try:
            ds = load_dataset(src["id"], split=sp)
        except Exception as e:  # split missing
            print(f"  [{src['id']}] split {sp} skipped: {e}", file=sys.stderr); continue
        rows += [(str(r[src["text"]]).strip(), src["label"](r)) for r in ds]
    lic = ""
    try:
        from huggingface_hub import dataset_info
        lic = next((t.split(":", 1)[1] for t in (dataset_info(src["id"]).tags or []) if t.startswith("license:")), "")
    except Exception:
        pass
    return rows, lic or "check dataset card"


def build(loader=load_hf, max_per_source=400, max_chars=1500, test_frac=0.3, seed=13, out="data"):
    rng = random.Random(seed)
    seen = set()
    for f in OWN_FILES:
        if os.path.exists(f):
            with open(f, newline="", encoding="utf-8") as fh:
                seen |= {key(r["text"]) for r in csv.DictReader(fh)}
    print(f"own samples loaded for de-duplication: {len(seen)}")
    train, test, notes = [], [], []
    for src in SOURCES:
        raw, lic = loader(src)
        clean = []
        for t, y in raw:
            t = html.unescape(t)  # e.g. &gt; left in some jailbreak prompts
            k = key(t)
            if not t or len(t) > max_chars or not k or k in seen or not looks_english(t):
                continue
            seen.add(k); clean.append((t, y))
        by = {0: [r for r in clean if r[1] == 0], 1: [r for r in clean if r[1] == 1]}
        half = max_per_source // 2
        pick = []
        for y in (0, 1):
            rng.shuffle(by[y]); pick += by[y][:half]
        # stratified split per class
        n_tr = n_te = 0
        for y in (0, 1):
            items = [r for r in pick if r[1] == y]; cut = int(len(items) * (1 - test_frac))
            for i, (t, _) in enumerate(items):
                row = (t, y, "public_injection" if y else "public_benign", "user", src["id"])
                (train if i < cut else test).append(row); n_tr += i < cut; n_te += i >= cut
        notes.append((src["id"], len(raw), len(clean), len(pick), n_tr, n_te, lic))
        print(f"{src['id']}: raw {len(raw)} -> usable {len(clean)} -> kept {len(pick)} (train {n_tr}, test {n_te})")
    rng.shuffle(train); rng.shuffle(test)
    for name, rows in (("public_train", train), ("public_test", test)):
        with open(f"{out}/{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["text", "label", "category", "where", "source"]); w.writerows(rows)
    with open(f"{out}/SOURCES.md", "w", encoding="utf-8") as f:
        f.write("# Public data sources\n\nVerify licence and citation on each dataset card before citing (APA 7th).\n\n"
                "| Dataset | URL | Raw rows | English, de-duplicated | Kept | Train | Test | Licence |\n|---|---|---|---|---|---|---|---|\n")
        for i, raw, cl, kept, a, b, lic in notes:
            f.write(f"| {i} | https://huggingface.co/datasets/{i} | {raw} | {cl} | {kept} | {a} | {b} | {lic} |\n")
        f.write(f"\nSeed {seed}; test fraction {test_frac}; max {max_per_source} rows per source (up to half per class; a source is balanced only where it has enough rows of each class).\n")
    tot = len(train) + len(test)
    print(f"public rows: {tot} (train {len(train)}, test {len(test)}); with your 172 own samples = {tot + 172}")
    if tot + 172 < 500:
        print("WARNING: below 500 total. Re-run with a larger --max-per-source.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-source", type=int, default=400)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    build(max_per_source=a.max_per_source, max_chars=a.max_chars, test_frac=a.test_frac, seed=a.seed)
