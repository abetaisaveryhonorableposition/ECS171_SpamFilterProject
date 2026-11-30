"""Web demo: paste an email and see the spam probability from a trained model.

Run from the repo root, with at least one model in models/
(Ryan's tfidf_linear_svm_tuned.joblib, or train them with src.train / src.tune):
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# saved pipelines call functions in src/, so src must be importable
sys.path.insert(0, str(ROOT))

from src.model_data import strip_mime
from src.sahami import PHRASES

MODELS_DIR = ROOT / "models"
DEFAULT_MODEL = "tfidf_linear_svm_tuned.joblib"  # best on newer email
# cutoffs where at most 1% of real email gets flagged (from PR #18), others start at 0.5
CUTOFFS = {"tfidf_linear_svm_tuned.joblib": 0.256}
STRICT_THRESHOLD = 0.999  # Sahami et al. (only flags spam at 99.9% confidence)

MODEL_LABELS = {
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}

EXAMPLES = {
    "Old-school spam (2002 style)": {
        "sender": "deals@cheap-offers.example.com",
        "to": "undisclosed-recipients",
        "subject": "FREE!!! Make $$$ fast - limited time",
        "body": (
            "Dear Friend,\n\nYou have been selected for a SPECIAL PROMOTION! "
            "Earn $5000 a week working from home. 100% FREE, no obligation. "
            "Click here now: http://cheap-offers.example.com/join\n\n"
            "To be removed from our list, reply with REMOVE."
        ),
    },
    "Modern phishing": {
        "sender": "Account Security <security@account-verify.example.com>",
        "to": "rlee@ucdavis.edu",
        "subject": "Action required: unusual sign-in activity",
        "body": (
            "Hi, close personal friend\n\nWe noticed an unusual sign-in to your account from a new device. "
            "For your security, please confirm your identity within 24 hours to avoid "
            "interruption of service.\n\nReview activity: https://account-verify.example.com/review\n\n"
            "Thank you,\nThe Security Team"
        ),
    },
    "Normal email": {
        "sender": "Alex Kim <akim@udavis.edu>",
        "to": "rlee@ucdavis.edu",
        "subject": "Re: notebook 05 results",
        "body": (
            "Hey all,\n\nI pushed the tuning results to the repo. The best settings are in "
            "report/best_params.json. Can we meet Sunday to rehearse the presentation?\n\nThanks,\nAlex"
        ),
    },
}
BLANK = {"sender": "", "to": "", "subject": "", "body": ""}


def describe(filename):
    stem = Path(filename).stem
    tuned = stem.endswith("_tuned")
    kind, _, name = stem.removesuffix("_tuned").partition("_")
    features = "TF-IDF" if kind == "tfidf" else "Sahami features"
    return f"{MODEL_LABELS.get(name, name)} ({features}{', tuned' if tuned else ''})"


# streamlit reruns this whole script on every click, so keep the loaded model in memory instead of reloading every time
@st.cache_resource
def load_model(path):
    return joblib.load(path)


def to_frame(sender, to, subject, body):
    # same columns training data has after src/model_data.py
    # training text is subject + body (text_clean), cleaned with strip_mime
    return pd.DataFrame([{
        "original_id": "demo",
        "label": 0,
        "text": strip_mime(f"{subject} {body}"),
        "key": "",
        "subject": subject,
        "sender": sender,
        "to": to,
        "decisions": "",
    }])


st.set_page_config(page_title="Spam Filter Demo", page_icon=":email:", layout="wide")
st.title("Spam filter demo")
st.caption(
    "ECS 171 project: do spam filters get worse over time? "
    "Every model here was trained only on SpamAssassin email from June 2001 to October 2002."
)

model_files = sorted(p.name for p in MODELS_DIR.glob("*.joblib"))
if not model_files:
    st.error("No models found in `models/`. Put Ryan's model file there, or train one with `python -m src.tune`.")
    st.stop()

model_names = {describe(f): f for f in model_files}
default_index = model_files.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_files else 0
chosen = st.sidebar.selectbox("Model", list(model_names), index=default_index)
model_file = model_names[chosen]

cutoff = st.sidebar.slider(
    "Spam cutoff",
    min_value=0.01, max_value=STRICT_THRESHOLD, step=0.001, format="%.3f",
    value=CUTOFFS.get(model_file, 0.5),
    key=f"cutoff-{model_file}",  # resets to that model's cutoff when you switch
)
st.sidebar.markdown(
    "An email is called spam if its spam probability is at or above the cutoff.\n\n"
    "- **0.256** (Linear SVM): at most 1% of real email gets flagged.\n"
    "- **0.999**: Sahami et al.'s (1998) strict setting, which protects real email "
    "but lets more spam through."
)

example = st.selectbox("Start from an example, or write your own", ["(blank)", *EXAMPLES])
values = EXAMPLES.get(example, BLANK)

# Keys include the example name so the fields refill when the example changes
sender = st.text_input("From", value=values["sender"], key=f"sender-{example}")
to = st.text_input("To", value=values["to"], key=f"to-{example}")
subject = st.text_input("Subject", value=values["subject"], key=f"subject-{example}")
body = st.text_area("Body", value=values["body"], height=220, key=f"body-{example}")

if st.button("Check email", type="primary"):
    if not body.strip() and not subject.strip():
        st.warning("Add a subject or body first.")
        st.stop()

    model = load_model(str(MODELS_DIR / model_file))
    spam_prob = float(model.predict_proba(to_frame(sender, to, subject, body))[0, 1])

    st.metric("Spam probability", f"{spam_prob:.1%}")
    st.progress(spam_prob)

    if spam_prob >= cutoff:
        st.error(f"Spam (probability is at or above the {cutoff:.3f} cutoff)")
    else:
        st.success(f"Not spam (probability is below the {cutoff:.3f} cutoff)")

    text = f"{subject} {body}".lower()
    found = [p for p in PHRASES if p in text]
    if found:
        st.markdown("**Hand-picked spam phrases found:** " + ", ".join(f"`{p}`" for p in found))
    else:
        st.markdown("**Hand-picked spam phrases found:** none")

with st.expander("What is this model looking at?"):
    st.write(
        "The pipeline turns the email's subject and body into the same features used in training: "
        "word features (TF-IDF weights, or the top words by mutual information for the Sahami set), "
        "plus simple statistics like length, links, capital letters, '!' and '$'. The Sahami models "
        "also use the sender and recipients. Because the models only saw 2001-2002 email, newer "
        "styles of spam, like modern phishing, can slip through."
    )