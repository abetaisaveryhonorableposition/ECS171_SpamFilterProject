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


if __name__ == "__main__":
    for name, d in make_splits().items():
        print(name, len(d), f"{d.label.mean():.1%} spam")
