from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline

from .baseline import score
from .features import make_features
from .models import MODELS
from .splits import load_split

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("sa_test", "trec2005", "trec2007")


def train(kind="sahami"):
    tr = load_split("sa_train")
    tests = {s: load_split(s) for s in TESTS}
    (ROOT / "models").mkdir(exist_ok=True)
    rows = []
    for name, make in MODELS.items():
        # 50k tfidf columns as dense is too big for hist gb
        if kind == "tfidf" and name == "gradient_boosting":
            continue
        # features + model in one pipeline so the demo can load a single file
        model = make_pipeline(make_features(kind), make()).fit(tr, tr.label)
        joblib.dump(model, ROOT / "models" / f"{kind}_{name}.joblib")
        for s, t in tests.items():
            rows.append({"features": kind, "model": name, "test": s, "n_test": len(t), **score(model, t, t.label)})
        print(kind, name, "done")
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    res = pd.concat([train("sahami"), train("tfidf")])
    res.to_csv(ROOT / "report" / "model_results.csv", index=False)
    print(res.to_string(index=False))
