from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

# the paper's model, words are 0/1 so bernoulli not multinomial
MODELS = {
    "naive_bayes": lambda: BernoulliNB(alpha=1.0),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000),
}
