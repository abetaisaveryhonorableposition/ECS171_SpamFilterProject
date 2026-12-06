# src

Shared code for the project. Run each step from the repo root as
`python -m src.<name>`; the main README lists the full pipeline order.

**Loading and cleaning**
- `preprocess.py` - runs the cleaning for each corpus
- `clean_data.py` - makes the cleaned csv for each corpus
- `load_spamassassin.py`, `load_trec2005.py`, `load_trec2007.py` - read each raw corpus
- `common.py` - shared row format, labels and email parsing
- `model_data.py` - loads the cleaned csvs, strips leftover MIME text, removes duplicates and label conflicts
- `sa_dates.py` - dates each SpamAssassin email from its Received headers
- `splits.py` - date-based train/test split of SpamAssassin, plus the TREC test sets

**Analysis and features**
- `eda.py` - data quality table and EDA plots
- `features.py` - TF-IDF word and bigram features plus text statistics
- `sahami.py` - Sahami-style features: top 500 words, 35 phrases and 19 non-text features

**Models and evaluation**
- `models.py` - the five models
- `baseline.py` - early random-split baseline
- `train.py` - trains with default settings and scores every test set
- `tune.py` - grid search on time-ordered folds
- `thresholds.py` - results at 0.5, 0.999 and the 1% false positive cutoff
- `reset_threshold.py` - re-picks the 1% cutoff on newer real email
