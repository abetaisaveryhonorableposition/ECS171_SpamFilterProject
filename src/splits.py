from pathlib import Path

import pandas as pd

from .model_data import load

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
TEST_FRAC = 0.1


def newest(df, frac):
    df = df.sort_values("date", kind="stable")
    return df.index[int(len(df) * (1 - frac)):]


def make_splits():
    # no date = not an email (corpus cmds files + a readme), drop
    sa = load("spamassassin").dropna(subset=["date"])
    # newest 10% of ham and of spam held out (the paper's next-week test)
    # per class bc sa spam is older than its ham, one cut leaves ~7% spam in test
    held = sa.groupby("label", group_keys=False).apply(lambda g: newest(g, TEST_FRAC)).explode()
    test = sa.index.isin(held)
    sets = {"sa_train": sa[~test].sort_values("date"), "sa_test": sa[test].sort_values("date")}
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


if __name__ == "__main__":
    sets = make_splits()
    save(sets)
    for name, d in sets.items():
        print(name, len(d), f"{d.label.mean():.1%} spam")
