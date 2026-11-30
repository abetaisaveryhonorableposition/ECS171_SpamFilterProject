from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from .baseline import score_probs
from .splits import load_split
from .train import TESTS
from .tune import time_folds

ROOT = Path(__file__).resolve().parents[1]
# losing real mail is worse than missing spam, so also check the paper's 99.9% threshold
THRESHOLDS = (0.5, 0.999)
TARGET_FPR = 0.01


def pick_threshold(model, tr, target_fpr=TARGET_FPR):
    # 99.9% only suits nb's extreme probs, so give each model its own cutoff for <= 1% ham flagged
    # fit a copy on the older folds, pick the cutoff on the newest fold, never look at the test sets
    a, b = time_folds(tr)[-1]
    p = clone(model).fit(tr.iloc[a], tr.label.iloc[a]).predict_proba(tr.iloc[b])[:, 1]
    ham = p[tr.label.iloc[b].to_numpy() == 0]
    return float(np.nextafter(np.quantile(ham, 1 - target_fpr), 1))


def run():
    tr = load_split("sa_train")
    tests = {s: load_split(s) for s in TESTS}
    rows = []
    for path in sorted((ROOT / "models").glob("*.joblib")):
        if path.stem.endswith("_tuned"):
            settings = "tuned"
        else:
            settings = "default"
        kind, _, name = path.stem.removesuffix("_tuned").partition("_")
        model = joblib.load(path)
        rules = {str(t): t for t in THRESHOLDS}
        rules["fpr_1pct"] = pick_threshold(model, tr)
        for s, t in tests.items():
            # probs once per test set, building features is the slow part
            p = model.predict_proba(t)[:, 1]
            for rule, threshold in rules.items():
                rows.append({
                    "features": kind,
                    "model": name,
                    "settings": settings,
                    "test": s,
                    "rule": rule,
                    "threshold": threshold,
                    "n_test": len(t),
                    **score_probs(t.label, p, threshold),
                })
        print(path.name, "done", flush=True)
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    res = run()
    res.to_csv(ROOT / "report" / "threshold_results.csv", index=False)
    print(res.to_string(index=False))
