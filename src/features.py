import re

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
STAT_NAMES = ["log_length", "log_urls", "upper_ratio", "digit_ratio", "log_exclaim", "log_dollar"]


def normalize(text):
    return EMAIL_RE.sub(" emailaddr ", URL_RE.sub(" httpaddr ", text)).lower()


def text_stats(texts):
    rows = []
    for t in texts:
        n = max(len(t), 1)
        rows.append([
            np.log1p(len(t)),
            np.log1p(len(URL_RE.findall(t))),
            sum(map(str.isupper, t)) / n,
            sum(map(str.isdigit, t)) / n,
            np.log1p(t.count("!")),
            np.log1p(t.count("$")),
        ])
    return np.array(rows)


def make_features(kind="tfidf", max_features=50_000):
    # tfidf = mid-quarter baseline, sahami = paper features, sahami_full adds attachments + html (sa / trec2005 only)
    if kind != "tfidf":
        # imported here bc sahami imports normalize from this file
        from .sahami import make_sahami
        parts = {
            "sahami_words": ("words",),
            "sahami_phrases": ("words", "phrases"),
            "sahami": ("words", "phrases", "meta"),
            "sahami_full": ("words", "phrases", "meta", "extra"),
        }
        return make_sahami(parts[kind])
    words = TfidfVectorizer(
        preprocessor=normalize,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        max_features=max_features,
        sublinear_tf=True,
    )
    stats = make_pipeline(FunctionTransformer(text_stats), MinMaxScaler(clip=True))
    # takes the whole dataframe now, same as the sahami sets
    return make_column_transformer((make_union(words, stats), "text"))
