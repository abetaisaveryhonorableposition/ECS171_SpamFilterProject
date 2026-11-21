from sklearn.feature_extraction.text import CountVectorizer

from .features import normalize


def make_words():
    # binary word presence like the paper, drop words in < 3 emails
    return CountVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b[^\W\d_]{2,}\b", min_df=3, binary=True)
