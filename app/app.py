"""Spam filter demo. Paste an email and see what our models think of it.

Needs these two files in models/ (made by python -m src.tune):
    tfidf_linear_svm_tuned.joblib, sahami_naive_bayes_tuned.joblib
Run from the repo root:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# the saved pipelines call code in src/, so it has to be importable
sys.path.insert(0, str(ROOT))

from src.model_data import strip_mime  # noqa: E402
from src.sahami import PHRASES  # noqa: E402

# name in the dropdown -> (model file, cutoff where ~1% of real 2002 email gets flagged)
# cutoffs are the fpr_1pct rows in report/threshold_results.csv
MODELS = {
    "Linear SVM": ("tfidf_linear_svm_tuned.joblib", 0.256),
    "Naive Bayes": ("sahami_naive_bayes_tuned.joblib", 0.790),
}
# real emails from our test sets, with the addresses swapped for example ones
EXAMPLES = json.loads((ROOT / "app" / "examples.json").read_text())


@st.cache_resource
def load_model(file):
    # cached so streamlit doesn't reload it on every click
    return joblib.load(ROOT / "models" / file)


def spam_prob(model, sender, to, subject, body):
    # same columns the models were trained on, text is subject + body like in training
    row = {"text": strip_mime(f"{subject} {body}"), "subject": subject, "sender": sender, "to": to}
    return float(model.predict_proba(pd.DataFrame([row]))[0, 1])


st.set_page_config(page_title="Spam filter demo", page_icon=":email:", layout="wide")
st.title("Spam filter demo")
st.caption("Both models were trained only on SpamAssassin email from 2001 and 2002.")

name = st.sidebar.selectbox("Model", list(MODELS))
file, start = MODELS[name]
# key has the model name so the slider resets when you switch models
cutoff = st.sidebar.slider("Spam cutoff", 0.01, 0.999, start, step=0.001, format="%.3f", key=f"cutoff-{name}")
st.sidebar.write("The cutoff starts where about 1% of real 2002 email gets flagged as spam. "
                 "Sahami et al. used 0.999.")

example = st.selectbox("Pick an example or type your own email", ["", *EXAMPLES])
email = EXAMPLES.get(example, {})
# keys have the example name so the fields refill when you pick a different one
sender = st.text_input("From", email.get("sender", ""), key=f"from-{example}")
to = st.text_input("To", email.get("to", ""), key=f"to-{example}")
subject = st.text_input("Subject", email.get("subject", ""), key=f"subject-{example}")
body = st.text_area("Body", email.get("body", ""), height=220, key=f"body-{example}")

if st.button("Check email", type="primary"):
    if not (subject.strip() or body.strip()):
        st.warning("Type a subject or a body first.")
        st.stop()

    p = spam_prob(load_model(file), sender, to, subject, body)
    st.metric("Spam probability", f"{p:.1%}")
    st.progress(p)
    if p >= cutoff:
        st.error("This looks like spam.")
    else:
        st.success("This looks like a real email.")

    text = f"{subject} {body}".lower()
    found = [phrase for phrase in PHRASES if phrase in text]
    if found:
        # escape $ so streamlit doesn't read it as math
        st.write("It has these phrases from our spam phrase list: " + ", ".join(found).replace("$", "\\$"))
    else:
        st.write("None of the phrases from our spam phrase list are in this email.")

with st.expander("What does the model look at?"):
    st.write(
        "The SVM looks at words and word pairs, plus the length, links, capital letters, and how many "
        "! and \\$ signs there are. Naive Bayes is set up like the paper, so it looks at the top words, "
        "35 hand-picked spam phrases, and who the email is from and to."
    )
