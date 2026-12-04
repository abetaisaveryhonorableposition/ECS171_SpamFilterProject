from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .baseline import score_probs
from .splits import load_split
from .thresholds import TARGET_FPR, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
# cheap fix for drift, keep the old model and only re-pick the 1% cutoff on a bit of new ham
NEW_HAM = (200, 1000)
SEEDS = range(5)
TESTS = ("trec2005", "trec2007")


def run():
    tr = load_split("sa_train")
    tests = {s: load_split(s) for s in TESTS}
    rows = []
    for path in sorted((ROOT / "models").glob("*_tuned.joblib")):
        kind, _, name = path.stem.removesuffix("_tuned").partition("_")
        model = joblib.load(path)
        old = pick_threshold(model, tr)
        for s, t in tests.items():
            p = model.predict_proba(t)[:, 1]
            y = t.label.to_numpy()
            ham = np.flatnonzero(y == 0)
            for n in NEW_HAM:
                for seed in SEEDS:
                    # trec has no usable dates, so the "new" ham is a random sample
                    pick = np.random.default_rng(seed).choice(ham, n, replace=False)
                    new = float(np.nextafter(np.quantile(p[pick], 1 - TARGET_FPR), 1))
                    # score both cutoffs on the same emails, minus the ones used to pick
                    rest = np.ones(len(y), bool)
                    rest[pick] = False
                    for rule, cut in (("old", old), ("reset", new)):
                        rows.append({"features": kind, "model": name, "test": s, "new_ham": n,
                                     "seed": seed, "rule": rule, "threshold": cut,
                                     **score_probs(y[rest], p[rest], cut)})
        print(path.name, "done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = run()
    res.round(4).to_csv(ROOT / "report" / "threshold_reset.csv", index=False)
    # average over the 5 random samples
    cols = ["recall", "f1", "fpr"]
    print(res.groupby(["test", "new_ham", "features", "model", "rule"])[cols].mean().round(3).to_string())
