import re
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SOURCES = ("spamassassin", "trec2005", "trec2007")
COLS = ["original_id", "label", "text_clean", "is_duplicate", "label_conflict",
        "subject_clean", "email_from_raw", "email_to_raw", "cleaning_decisions"]

# leftover mime structure, mostly in the kaggle trec2007 export
MIME = [
    r"=\?[\w-]+\?[QBqb]\?[^?]*\?=",
    r"(?i:\b(content-[\w-]+|mime-version)\s*:\s*[^\s;]+(\s*;\s*[\w-]+\s*=\s*(\"[^\"]*\"|[^\s;]+))*)",
    r"(?i:\b(charset|boundary|filename|name)\s*=\s*(\"[^\"]*\"|[^\s;]+))",
    r"-{2,}[\w.=]{16,}-*",
    r"\b[A-Za-z0-9+/]{40,}={0,2}",
    r"=[0-9A-F]{2}|=(?=\s|$)",
]
MIME_RE = re.compile("|".join(f"(?:{p})" for p in MIME))


def strip_mime(text):
    return re.sub(r"\s+", " ", MIME_RE.sub(" ", text)).strip()


def load(source, data_dir=PROCESSED):
    df = pd.read_csv(Path(data_dir) / f"{source}_clean.csv", usecols=COLS, dtype=str, keep_default_na=False)
    df = df[(df.is_duplicate == "0") & (df.label_conflict == "0") & df.label.isin(["0", "1"])]
    df = df.assign(label=df.label.astype(int), text=df.text_clean.map(strip_mime))
    # dedupe again after stripping, on letters only
    df = df.assign(key=df.text.str.lower().str.replace(r"[^a-z]+", "", regex=True))
    df = df[(df.key != "") & (df.groupby("key").label.transform("nunique") == 1)]
    df = df.drop_duplicates("key")
    # header bits for the paper's non-text features
    df = df.assign(subject=df.subject_clean.map(strip_mime), sender=df.email_from_raw,
                   to=df.email_to_raw, decisions=df.cleaning_decisions)
    cols = ["original_id", "label", "text", "key", "subject", "sender", "to", "decisions"]
    dates = Path(data_dir) / f"{source}_dates.csv"
    if dates.exists():
        # just attach dates, same rows + order so the baseline split doesnt move
        df = df.merge(pd.read_csv(dates, parse_dates=["date"]), on="original_id", how="left")
        cols.insert(1, "date")
    return df[cols].reset_index(drop=True)
