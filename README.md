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
| baseline | `python -m src.baseline` | `report/baseline_results.csv` (early random-split check) |
| train | `python -m src.train` | `models/*.joblib`, `report/model_results.csv` (default settings) |
| tune | `python -m src.tune` | `models/*_tuned.joblib`, `report/tuning_results.csv`, `report/best_params.json` |
| thresholds | `python -m src.thresholds` | `report/threshold_results.csv` (0.5, 0.999 and the 1% false positive cutoff) |
| threshold reset | `python -m src.reset_threshold` | `report/threshold_reset.csv` (old 1% cutoff vs one re-picked on 200 or 1000 trec ham) |
| figures | `notebooks/04` to `06` | `figures/model_f1_by_test.png`, `tuning_default_vs_best.png`, `eval_*.png` |

To rerun everything after setup, in this order:

```bash
python -m src.sa_dates
python -m src.splits
python -m src.train
python -m src.tune
python -m src.thresholds
python -m src.reset_threshold
```

Tuning is the slow step. Notebooks 04 to 06 read the csvs in `report/` (04 also loads the saved models) instead of retraining, so they're quick.

## Results

Every model is trained only on SpamAssassin email from Jun 2001 to Oct 2002 and tested on the newest 10% of SpamAssassin (Sep to Dec 2002), TREC 2005 and TREC 2007. On the newest SpamAssassin email all tuned models get a PR-AUC of 0.97 to 1.00. On TREC 2007 that drops to 0.83 to 0.95, with the paper's Naive Bayes near the bottom and the TF-IDF linear SVM best. A cutoff meant to flag 1% of real email flags 1.4 to 3.3% of held-out 2002 email but 7 to 19% of real 2007 email. Re-picking the cutoff on 1,000 real TREC 2007 emails brings that back to about 1%, but the SVM then catches 44% of spam instead of 74%. The TREC sets also come from other sources, so not all of the drop is from time. Full numbers are in `notebooks/06_eval.ipynb` and `report/threshold_reset.csv`.

## Demo

The models aren't in the repo (`models/` is ignored), so run `python -m src.tune` first or get the two files the demo needs, `tfidf_linear_svm_tuned.joblib` and `sahami_naive_bayes_tuned.joblib`, and put them in `models/`. Then from the repo root:

```bash
streamlit run app/app.py
```

It opens at http://localhost:8501.

## Layout

- `src/` shared code
- `notebooks/` 01 preprocessing, 02 eda, 03 features, 04 training, 05 tuning, 06 eval
- `report/` result tables (csv)
- `app/` streamlit demo
- `figures/` plots
