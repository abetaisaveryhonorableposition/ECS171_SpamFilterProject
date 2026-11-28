from pathlib import Path

import joblib
import pandas as pd

from .baseline import score_probs
from .splits import load_split
from .train import TESTS

ROOT = Path(__file__).resolve().parents[1]
# losing real mail is worse than missing spam, so also check the paper's 99.9% threshold
THRESHOLDS = (0.5, 0.999)


def run():
    tests = {s: load_split(s) for s in TESTS}
    rows = []
    for path in sorted((ROOT / "models").glob("*.joblib")):
        if path.stem.endswith("_tuned"):
            settings = "tuned"
        else:
            settings = "default"
        kind, _, name = path.stem.removesuffix("_tuned").partition("_")
        model = joblib.load(path)
        for s, t in tests.items():
            # probs once per test set, building features is the slow part
            p = model.predict_proba(t)[:, 1]
            for threshold in THRESHOLDS:
                rows.append({
                    "features": kind,
                    "model": name,
                    "settings": settings,
                    "test": s,
                    "threshold": threshold,
                    "n_test": len(t),
                    **score_probs(t.label, p, threshold),
                })
        print(path.name, "done")
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    res = run()
    res.to_csv(ROOT / "report" / "threshold_results.csv", index=False)
    print(res.to_string(index=False))
