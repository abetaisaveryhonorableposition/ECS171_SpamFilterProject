import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline

from .features import make_features
from .models import MODELS
from .splits import load_split

ROOT = Path(__file__).resolve().parents[1]

# small grids, kept to what we can run on a laptop
GRIDS = {
    "naive_bayes": {"bernoullinb__alpha": [0.1, 0.5, 1.0, 2.0]},
    "logistic_regression": {"logisticregression__C": [0.01, 0.1, 1, 10]},
    "linear_svm": {"calibratedclassifiercv__estimator__C": [0.01, 0.1, 1, 10]},
    "random_forest": {
        "randomforestclassifier__max_depth": [None, 20],
        "randomforestclassifier__min_samples_leaf": [1, 3],
        "randomforestclassifier__max_features": ["sqrt", 0.1],
    },
    "gradient_boosting": {
        "pipeline__histgradientboostingclassifier__learning_rate": [0.05, 0.1],
        "pipeline__histgradientboostingclassifier__max_iter": [100, 300],
        "pipeline__histgradientboostingclassifier__max_leaf_nodes": [15, 31],
    },
}
# paper picked 500 words without tuning, try a few
K_GRID = {"columntransformer__words__selectkbest__k": [250, 500, 1000]}


def time_folds(df, n=5):
    # always validate on newer email than we train on
    # ordered by date within each class (same as the test split), plain date order leaves a fold with 0% spam
    rank = df.groupby("label").date.rank(pct=True, method="first")
    order = np.argsort(rank.to_numpy(), kind="stable")
    return [(order[a], order[b]) for a, b in TimeSeriesSplit(n).split(order)]


def tune(kind="sahami"):
    tr = load_split("sa_train")
    folds = time_folds(tr)
    rows, best = [], {}
    for name, make in MODELS.items():
        if kind == "tfidf" and name == "gradient_boosting":
            continue
        model = make_pipeline(make_features(kind), make())
        grid = {**GRIDS[name], **(K_GRID if kind == "sahami" else {})}
        # pr-auc, doesnt depend on a threshold and ok with ~30% spam
        gs = GridSearchCV(model, grid, cv=folds, scoring="average_precision", n_jobs=4).fit(tr, tr.label)
        # where the default settings landed, for comparison
        start = {k: model.get_params()[k] for k in grid}
        i = next(i for i, p in enumerate(gs.cv_results_["params"]) if p == start)
        rows.append({"features": kind, "model": name, "default_cv_ap": gs.cv_results_["mean_test_score"][i],
                     "best_cv_ap": gs.best_score_, "best_params": json.dumps(gs.best_params_)})
        best[name] = gs.best_params_
        # refit on all of sa_train with the best settings
        joblib.dump(gs.best_estimator_, ROOT / "models" / f"{kind}_{name}_tuned.joblib")
        print(kind, name, round(gs.best_score_, 4), gs.best_params_)
    return pd.DataFrame(rows).round(4), best


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    out, params = [], {}
    for kind in ("sahami", "tfidf"):
        res, params[kind] = tune(kind)
        out.append(res)
    pd.concat(out).to_csv(ROOT / "report" / "tuning_results.csv", index=False)
    json.dump(params, open(ROOT / "report" / "best_params.json", "w"), indent=1)
