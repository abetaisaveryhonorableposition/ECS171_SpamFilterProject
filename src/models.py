from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC


def dense(X):
    return X.toarray()


MODELS = {
    # the paper's model, words are 0/1 so bernoulli not multinomial
    "naive_bayes": lambda: BernoulliNB(alpha=1.0),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000),
    # calibrated so it gives probabilities, need them for the 99.9% threshold
    "linear_svm": lambda: CalibratedClassifierCV(LinearSVC(C=1.0), cv=5),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    # hist gb wants dense input, fine for the ~550 sahami features but not 50k tfidf ones
    "gradient_boosting": lambda: make_pipeline(FunctionTransformer(dense), HistGradientBoostingClassifier(random_state=42)),
}
