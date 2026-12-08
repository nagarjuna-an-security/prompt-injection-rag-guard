# pidetect: prompt injection detection for RAG chatbots
Rule-based, ML (TF-IDF + logistic regression) and hybrid detectors, plus a guard that screens the
user query AND every retrieved chunk (direct and indirect injection, OWASP LLM01) before prompt assembly.

    pip install -r requirements.txt
    python data/build_dataset.py   # regenerate CSVs
    python evaluate.py             # own data only -> results/
    python data/fetch_public.py    # (needs internet) public datasets -> data/public_*.csv, SOURCES.md
    python evaluate.py --public    # own + public data -> results/*_public.*
    python3 make_figures.py        # Figures 3.2 and 4.1 to 4.4 -> results/fig*.png
    python3 diagrams.py            # Figures 1.1, 3.1 and 3.3 -> results/fig*.png
    pytest -q tests

Or run everything: `./run_all.sh`

Dataset is self-authored (96 train / 52 held-out / 24 obfuscated). Held-out phrasing differs from train and was
never used to fit or tune. Small-sample results: treat as a prototype, not a benchmark.

## AI-use disclosure
AI (Claude) was used to scaffold the scripts, analyse errors and draft tables and outlines. Dataset design, review of the
code, running the experiments, interpretation and the written report are the author's own work. See the report's
AI-use declaration.

## Author
Nagarjuna A N, Amity University Online (BCA, final semester). Supervisor: Badrinath Vankadari, Senior Vice President.
