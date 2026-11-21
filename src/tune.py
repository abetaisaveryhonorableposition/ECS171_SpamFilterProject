import numpy as np
from sklearn.model_selection import TimeSeriesSplit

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
