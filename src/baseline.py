from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .features import make_features
from .model_data import load

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "naive_bayes": lambda: MultinomialNB(alpha=0.1),
    "linear_svm": lambda: LinearSVC(C=1.0),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}


def score(model, X, y, threshold = None):
    if threshold == None:
        pred = model.predict(X)
    else:
        # if spam probability meets threshold in range, is spam
        spam_prob = model.predict_proba(X)[:, 1]
        pred = (spam_prob >= threshold).astype(int)
    s = model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "fpr": fp / (fp + tn),
        "auc": roc_auc_score(y, s),
    }


def score_probs(y, p, threshold):
    # same as score() but from spam probs we already have, so features only get built once per test set
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "fpr": fp / (fp + tn),
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    }


# mid-quarter baseline, only sa + trec2007
def run(sources=("spamassassin", "trec2007")):
    data = {s: load(s) for s in sources}
    rows = []
    for src, df in data.items():
        train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
        tests = {src: test}
        tests.update({s: d[~d.key.isin(df.key)] for s, d in data.items() if s != src})
        feats = make_features()
        X = feats.fit_transform(train)
        Xt = {s: feats.transform(t) for s, t in tests.items()}
        for name, make in MODELS.items():
            model = make().fit(X, train.label)
            for s, t in tests.items():
                rows.append({"train": src, "test": s, "model": name, "n_test": len(t), **score(model, Xt[s], t.label)})
    return pd.DataFrame(rows).round(4)


def plot(res, path):
    import matplotlib.pyplot as plt

    f1 = res[res.train == "spamassassin"].pivot(index="model", columns="test", values="f1")
    ax = f1[["spamassassin", "trec2007"]].plot.bar(rot=0, color=["#b0b0b0", "#2878B5"], figsize=(6.5, 3.5), width=0.7)
    ax.set(xlabel="", ylabel="spam F1", ylim=(0, 1.2), title="Trained on SpamAssassin: F1 on held-out vs newer email")
    ax.legend(["SpamAssassin held-out 20%", "TREC 2007"], frameon=False, loc="upper center", ncol=2)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=200)


if __name__ == "__main__":
    res = run()
    res.to_csv(ROOT / "report" / "baseline_results.csv", index=False)
    plot(res, ROOT / "figures" / "baseline_f1_drift.png")
    print(res.to_string(index=False))
