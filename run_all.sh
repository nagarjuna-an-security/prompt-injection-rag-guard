#!/usr/bin/env bash
# Reproduces every number and figure in the report. Needs Python 3.9+ and internet for step 2.
set -euo pipefail
python3 -m pip install -r requirements.txt
python3 data/fetch_public.py            # public datasets -> data/public_*.csv, data/SOURCES.md
python3 evaluate.py --public            # own + public data -> results/*_public.json
python3 cross_source.py                 # leave-one-source-out -> results/cross_source.json
python3 make_figures.py                 # Figures 3.2 and 4.1 to 4.4 -> results/fig*.png
python3 diagrams.py                     # Figures 1.1, 3.1 and 3.3 (diagrams) -> results/fig*.png
python3 -m pytest -q tests              # RAG guard tests
