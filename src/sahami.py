import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import make_pipeline

from .features import normalize

# ~35 hand picked like the paper, first 3 are the paper's own examples, last 5 for newer phishing spam
PHRASES = [
    "free!", "only $", "be over 21",
    "click here", "act now", "limited time", "100% free", "risk free", "money back",
    "order now", "call now", "special promotion", "you have been selected", "dear friend",
    "this is not spam", "to be removed", "remove you from", "no obligation", "credit card",
    "earn $", "extra income", "work from home", "lose weight", "viagra", "winner",
    "congratulations", "cash bonus", "lowest price", "save up to", "best price",
    "verify your account", "confirm your password", "update your information",
    "account suspended", "unusual activity",
]


def binary_mi(X, y):
    # mutual info between each 0/1 column and the label, from counts so its quick on sparse
    X = sparse.csr_matrix(X > 0, dtype=np.float64)
    y = np.asarray(y)
    n, spam = len(y), y.sum()
    has = np.asarray(X.sum(0)).ravel()
    both = np.asarray(X[y == 1].sum(0)).ravel()
    cells = [
        (both, has, spam),
        (has - both, has, n - spam),
        (spam - both, n - has, spam),
        (n - spam - has + both, n - has, n - spam),
    ]
    mi = np.zeros(X.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        for joint, x, c in cells:
            mi += np.where(joint > 0, joint / n * np.log(joint * n / (x * c)), 0)
    return mi


def make_words(k=500):
    # binary word presence like the paper, drop words in < 3 emails, keep top k by mi
    words = CountVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b[^\W\d_]{2,}\b", min_df=3, binary=True)
    return make_pipeline(words, SelectKBest(binary_mi, k=k))


def phrase_features(texts):
    texts = [t.lower() for t in texts]
    return sparse.csr_matrix([[p in t for p in PHRASES] for t in texts], dtype=np.float64)
