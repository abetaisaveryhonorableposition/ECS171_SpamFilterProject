import numpy as np
from sklearn.model_selection import TimeSeriesSplit


def time_folds(df, n=5):
    # always validate on newer email than we train on
    # ordered by date within each class (same as the test split), plain date order leaves a fold with 0% spam
    rank = df.groupby("label").date.rank(pct=True, method="first")
    order = np.argsort(rank.to_numpy(), kind="stable")
    return [(order[a], order[b]) for a, b in TimeSeriesSplit(n).split(order)]
