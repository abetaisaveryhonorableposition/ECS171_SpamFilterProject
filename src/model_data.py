import re
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SOURCES = ("spamassassin", "trec2007")
COLS = ["label", "text_clean", "content_sha256", "is_duplicate", "label_conflict"]


def load(source, data_dir=PROCESSED):
    df = pd.read_csv(Path(data_dir) / f"{source}_clean.csv", usecols=COLS, dtype=str, keep_default_na=False)
    df = df[(df.is_duplicate == "0") & (df.label_conflict == "0") & df.label.isin(["0", "1"])]
    df = df.assign(label=df.label.astype(int), text=df.text_clean)
    df = df[df.text.str.strip() != ""]
    return df[["label", "text", "content_sha256"]].reset_index(drop=True)
