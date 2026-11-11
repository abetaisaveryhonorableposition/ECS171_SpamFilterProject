import re

from sklearn.feature_extraction.text import TfidfVectorizer

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def normalize(text):
    return EMAIL_RE.sub(" emailaddr ", URL_RE.sub(" httpaddr ", text)).lower()


def make_features(max_features=50_000):
    return TfidfVectorizer(
        preprocessor=normalize,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        max_features=max_features,
        sublinear_tf=True,
    )
