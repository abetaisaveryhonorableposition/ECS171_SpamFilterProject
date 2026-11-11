import re
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SOURCES = ("spamassassin", "trec2007")
COLS = ["label", "text_clean", "content_sha256", "is_duplicate", "label_conflict"]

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
    df = df[df.text.str.strip() != ""]
    return df[["label", "text", "content_sha256"]].reset_index(drop=True)
