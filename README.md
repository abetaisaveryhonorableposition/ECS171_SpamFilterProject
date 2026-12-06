# ECS171 Spam Filter Project

This project looks at how much worse a spam filter gets when it's trained on old email and then used on newer email, and whether other common models hold up better than the Naive Bayes filter from Sahami et al. (1998). We train on the SpamAssassin public corpus, which has email from June 2001 to December 2002, and test on TREC 2005 and a Kaggle copy of TREC 2007.

## Setup

```bash
brew install git-lfs        # mac, once
git lfs install --local
git lfs pull --include "data/processed/*_clean.csv"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The cleaned csvs in `data/processed/` are stored with git lfs and come to about 2.2 GB. The pull above skips `combined_emails.csv`, which is about 1 GB and isn't needed for the models. We'd recommend running everything locally, since Codespaces runs out of disk space.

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

To rerun everything after setup, run these in order:

```bash
python -m src.sa_dates
python -m src.splits
python -m src.train
python -m src.tune
python -m src.thresholds
python -m src.reset_threshold
```

Tuning is the slowest step. Notebooks 04 to 06 just read the csvs in `report/` instead of retraining (04 also loads the saved models), so they only take a few seconds to run.

## Results

Every model is trained only on SpamAssassin email from June 2001 to October 2002, and then tested without retraining on the newest 10% of SpamAssassin (September to December 2002), TREC 2005 and TREC 2007. On the newest SpamAssassin email all the tuned models get a PR-AUC between 0.97 and 1.00, but on TREC 2007 this drops to between 0.83 and 0.95, with the paper's Naive Bayes near the bottom and the TF-IDF linear SVM doing best.

The bigger problem is the threshold. A cutoff that was meant to flag 1% of real email flags 1.4 to 3.3% of the held-out 2002 email, but 7 to 19% of the real email in TREC 2007. If we pick the cutoff again using 1,000 real TREC 2007 emails, false positives go back down to about 1%, but the SVM then only catches 44% of the spam instead of 74%, so the model really needs to be retrained. Since the TREC sets also come from different sources than SpamAssassin, not all of this drop is because the email is newer.

The full numbers are in `notebooks/06_eval.ipynb` and `report/threshold_reset.csv`.

## Demo

The demo is a Streamlit page where you paste in an email with sender, recipient, subject, and body) and see what our two models, Bernoulli NB and Linear SVM, think of it.  Both are trained on 2001 - 2002 SpamAssassin data. For each model, we see the spam probability and whether it would go to inbox or spam folder at the 1% false positive cutoff.  There are four real emails from the test sets with made up addresses, including a 2007 spam that SVM catches but Naive Bayes misses.

# Running the model yourself

The trained models aren't in the repo because `models/` is in `.gitignore`. To run the demo you either need to run `python -m src.tune` first, or get the two model files it uses, `tfidf_linear_svm_tuned.joblib` and `sahami_naive_bayes_tuned.joblib`, and put them in `models/`. Then run this from the repo root, and the demo will open in your browser at http://localhost:8501.

```bash
streamlit run app/app.py
```
# Youtube Video Link

**Video:** [watch demo](https://youtu.be/wEUXI6oARAI)

## Layout

- `src/` has the shared code for loading, cleaning, features and models
- `notebooks/` has 01 preprocessing, 02 eda, 03 features, 04 training, 05 tuning and 06 eval
- `report/` has the result tables as csvs
- `app/` has the streamlit demo
- `figures/` has the plots
