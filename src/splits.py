from pathlib import Path

import pandas as pd

from .model_data import load

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
TEST_FRAC = 0.1


def make_splits():
    # no date = not an email (corpus cmds files + a readme), drop
    sa = load("spamassassin").dropna(subset=["date"]).sort_values("date", kind="stable")
    # newest 10% of ham and of spam held out, like the paper's next-week test
    # cut per class bc sa spam is older than its ham, one cut leaves ~7% spam in test
    cut = sa.groupby("label").date.transform(lambda x: x.quantile(1 - TEST_FRAC))
    test = sa.date > cut
    sets = {"sa_train": sa[~test], "sa_test": sa[test]}
    for s in ("trec2005", "trec2007"):
        d = load(s)
        # drop anything already in training
        sets[s] = d[~d.key.isin(sets["sa_train"].key)]
    return sets


def save(sets):
    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, d in sets.items():
        d[["original_id", "label"]].to_csv(SPLITS / f"{name}.csv", index=False)


def load_split(name):
    # same rows for everyone, rebuilt from the cleaned csvs + saved ids
    ids = pd.read_csv(SPLITS / f"{name}.csv", dtype={"original_id": str})
    source = "spamassassin" if name.startswith("sa_") else name
    return ids[["original_id"]].merge(load(source), on="original_id")


def summary(sets):
    rows = []
    for name, d in sets.items():
        # trec copies have no dates
        has_date = "date" in d
        rows.append({
            "split": name,
            "rows": len(d),
            "spam": d.label.sum(),
            "spam_pct": round(100 * d.label.mean(), 1),
            "first_date": d.date.min().date() if has_date else "",
            "last_date": d.date.max().date() if has_date else "",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sets = make_splits()
    save(sets)
    res = summary(sets)
    res.to_csv(ROOT / "report" / "split_summary.csv", index=False)
    print(res.to_string(index=False))
