from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import LinearSVC

# the paper's model, words are 0/1 so bernoulli not multinomial
MODELS = {
    "naive_bayes": lambda: BernoulliNB(alpha=1.0),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000),
    # calibrated so it gives probabilities, need them for the 99.9% threshold
    "linear_svm": lambda: CalibratedClassifierCV(LinearSVC(C=1.0), cv=5),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
}
