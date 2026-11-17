# ECS171 Spam Filter Project

How much worse does a spam filter trained on old email do on newer email, and do SVM / random forest hold up over time?

Data: SpamAssassin public corpus (emails from Jun 2001 to Dec 2002, released 2002-05), TREC 2005, TREC 2007 public corpus (kaggle export).

## Setup

```bash
brew install git-lfs        # mac, once
git lfs install --local
git lfs pull --include "data/processed/*_clean.csv"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The cleaned csvs in `data/processed/` are stored with git lfs (~2.2 GB). `combined_emails.csv` (1 GB) isn't needed for modelling, so the pull above skips it. Run code locally, codespaces runs out of space.

## Pipeline

| step | code | output |
| --- | --- | --- |
| clean raw corpora | `python -m src.preprocess` | `data/processed/*_clean.csv` |
| eda | `python -m src.eda` | `report/data_quality.csv`, `figures/` |
| modelling data | `src/model_data.py` | dedupe, drop conflicts, strip mime |
| sa dates | `python -m src.sa_dates` | `data/processed/spamassassin_dates.csv` (downloads the raw sa archives, ~13 MB) |
| splits | `python -m src.splits` | `data/splits/*.csv`, `report/split_summary.csv` |
| features | `src/features.py` | tf-idf + text stats |
| baseline | `python -m src.baseline` | `report/baseline_results.csv` |

## Layout

- `src/` shared code
- `notebooks/` 01 preprocessing, 02 eda, 03 features, 04 training, 05 tuning, 06 eval
- `report/` tables and write-up
- `figures/` plots
