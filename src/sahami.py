import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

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


def meta_features(df):
    # ~20 non-text 0/1 features like the paper, only fields all 3 corpora have
    subj, text = df.subject, df.text
    tld = df.sender.str.lower().str.extract(r"@[\w.-]+\.([a-z]+)", expand=False).fillna("")
    letters = text.str.count(r"[A-Za-z]").clip(lower=1)
    feats = {
        # paper: junk subjects like "$$$$ BIG MONEY $$$$", >5% symbols
        "subj_symbols": subj.str.count(r"[^\w\s]") / subj.str.len().clip(lower=1) > 0.05,
        "subj_caps": subj.str.count(r"[A-Z]") / subj.str.count(r"[A-Za-z]").clip(lower=1) > 0.5,
        "subj_exclaim": subj.str.contains("!", regex=False),
        "subj_dollar": subj.str.contains("$", regex=False),
        "subj_empty": subj.str.strip() == "",
        # paper: junk is almost never from .edu
        "from_com": tld == "com",
        "from_edu": tld == "edu",
        "from_org": tld == "org",
        "from_net": tld == "net",
        # paper: known senders show up as a name, not a bare address
        "from_named": df.sender.str.contains(r"\S.*<", regex=True),
        "from_digits": df.sender.str.extract(r"([\w.+-]+)@", expand=False).fillna("").str.count(r"\d") >= 3,
        # paper: sent to a list vs to you
        "to_many": df.to.str.count("@") > 1,
        "to_empty": df.to.str.strip() == "",
        "has_url": text.str.contains(r"https?://|www\.", regex=True),
        "many_urls": text.str.count(r"https?://|www\.") > 3,
        "exclaim_run": text.str.contains("!!!", regex=False),
        "dollar_amount": text.str.contains(r"\$\s?\d", regex=True),
        "caps_heavy": text.str.count(r"[A-Z]") / letters > 0.3,
        "short": text.str.split().str.len() < 50,
    }
    return sparse.csr_matrix(np.column_stack(list(feats.values())), dtype=np.float64)


def extra_features(df):
    # only sa + trec2005 have these, the kaggle trec2007 export lost attachments and html
    d = df.decisions
    return sparse.csr_matrix(np.column_stack([d.str.contains("attachment"), d.str.contains("text/html")]), dtype=np.float64)


META = ["subj_symbols", "subj_caps", "subj_exclaim", "subj_dollar", "subj_empty", "from_com", "from_edu",
        "from_org", "from_net", "from_named", "from_digits", "to_many", "to_empty", "has_url", "many_urls",
        "exclaim_run", "dollar_amount", "caps_heavy", "short"]


def make_sahami(parts=("words", "phrases", "meta"), k=500):
    # pick parts so we can redo the paper's words -> + phrases -> + domain features table
    blocks = {
        "words": (make_words(k), "text"),
        "phrases": (FunctionTransformer(phrase_features), "text"),
        "meta": (FunctionTransformer(meta_features), ["subject", "sender", "to", "text"]),
        "extra": (FunctionTransformer(extra_features), ["decisions"]),
    }
    return ColumnTransformer([(p, *blocks[p]) for p in parts])
