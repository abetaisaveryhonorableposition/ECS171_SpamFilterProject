"""Spam filter demo. Shows what two filters trained on 2001-02 email think of one email.

Needs these two files in models/ (made by python -m src.tune):
    tfidf_linear_svm_tuned.joblib, sahami_naive_bayes_tuned.joblib
Run from the repo root:
    streamlit run app/app.py
"""
import html
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# the saved pipelines call code in src/, so it has to be importable
sys.path.insert(0, str(ROOT))

from src.model_data import strip_mime  # noqa: E402

# name -> (model file, cutoff where ~1% of real 2002 email gets flagged, from report/threshold_results.csv)
MODELS = {
    "Naive Bayes, the model from the paper": ("sahami_naive_bayes_tuned.joblib", 0.790),
    "Linear SVM": ("tfidf_linear_svm_tuned.joblib", 0.256),
}
# real emails from our test sets, with the addresses swapped for example ones
EXAMPLES = json.loads((ROOT / "app" / "examples.json").read_text())
FIELDS = ("sender", "to", "subject", "body")
# same word pattern the models use (2+ letters, no digits)
WORD_RE = re.compile(r"\b[^\W\d_]{2,}\b")

st.set_page_config(page_title="Spam filter demo", page_icon=":email:")
# hide streamlit's own menu bar, and style the two result cards
st.markdown("""
<style>
header, footer, #MainMenu, [data-testid="stToolbar"] {display: none !important;}
.block-container {padding-top: 2rem; max-width: 820px;}
.stButton button, .stButton button * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
.stButton button {height: 100%; min-height: 3rem;}
.card {border-radius: 8px; padding: 1rem 1.2rem;}
.card.spam {background: mistyrose; border: 1px solid pink;}
.card.inbox {background: honeydew; border: 1px solid darkseagreen;}
.card .name {font-size: 0.9rem; color: dimgray;}
.card .word {font-size: 2.2rem; font-weight: 700; margin: 0.2rem 0;}
.card.spam .word {color: firebrick;}
.card.inbox .word {color: forestgreen;}
.card .pct {font-size: 0.95rem; color: dimgray;}
.why {font-size: 0.85rem; color: dimgray; margin: 0.6rem 0 0.2rem;}
.chip {display: inline-block; border-radius: 999px; padding: 0.1rem 0.55rem; margin: 0.15rem 0.2rem 0 0; font-size: 0.85rem;}
.chip.up {background: mistyrose; color: firebrick;}
.chip.down {background: honeydew; color: forestgreen;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(file):
    return joblib.load(ROOT / "models" / file)


def spam_prob(file, email):
    # same columns the models were trained on, text is subject + body like in training
    row = {"text": strip_mime(f"{email['subject']} {email['body']}"), "subject": email["subject"],
           "sender": email["sender"], "to": email["to"]}
    return float(load_model(file).predict_proba(pd.DataFrame([row]))[0, 1])


def to_frame(emails):
    # same columns as spam_prob, but for a list of emails so the model scores them all at once
    rows = []
    for email in emails:
        rows.append({"text": strip_mime(f"{email['subject']} {email['body']}"), "subject": email["subject"],
                     "sender": email["sender"], "to": email["to"]})
    return pd.DataFrame(rows)


def log_odds(model, df):
    # log odds instead of the probability, so a word still counts when the model is already 100% sure
    if hasattr(model, "predict_log_proba"):
        lp = model.predict_log_proba(df)
        return lp[:, 1] - lp[:, 0]
    # the calibrated svm has no predict_log_proba, so work it out from the probability
    p = np.clip(model.predict_proba(df)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


@st.cache_data(show_spinner=False)
def word_effects(file, email, top=5):
    # take each word out of the email one at a time and see how much the model changes its mind
    words = sorted({w.lower() for w in WORD_RE.findall(f"{email['subject']} {email['body']}")})[:300]
    emails = [email]
    for w in words:
        drop = re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE)
        emails.append({**email, "subject": drop.sub(" ", email["subject"]), "body": drop.sub(" ", email["body"])})
    lo = log_odds(load_model(file), to_frame(emails))
    # how much the score fell when the word was taken out, > 0 means the word pushed toward spam
    effect = lo[0] - lo[1:]
    order = np.argsort(effect)
    up = [words[i] for i in order[::-1][:top] if effect[i] > 0.01]
    down = [words[i] for i in order[:top] if effect[i] < -0.01]
    return up, down


def chips(words, kind):
    return "".join(f'<span class="chip {kind}">{html.escape(w)}</span>' for w in words) or "none"


def fill(name):
    # put an example (or nothing) into the boxes
    email = EXAMPLES.get(name, {})
    for f in FIELDS:
        st.session_state[f] = email.get(f, "")
    st.session_state.picked = name


for f in FIELDS:
    st.session_state.setdefault(f, "")
st.session_state.setdefault("picked", "")

st.title("Spam filter demo")
st.write("Both models below were trained only on email from 2001 and 2002. Pick one of our examples, which are "
         "real emails from our test sets, or clear the boxes and paste in your own.")

for col, name in zip(st.columns(len(EXAMPLES) + 1), [*EXAMPLES, "Clear"]):
    col.button(name, on_click=fill, args=(name,), use_container_width=True,
               type="primary" if name == st.session_state.picked else "secondary")

left, right = st.columns(2)
left.text_input("From", key="sender")
right.text_input("To", key="to")
st.text_input("Subject", key="subject")
st.text_area("Body", key="body", height=130)

email = {f: st.session_state[f] for f in FIELDS}
if email["subject"].strip() or email["body"].strip():
    for col, (name, (file, cutoff)) in zip(st.columns(2), MODELS.items()):
        p = spam_prob(file, email)
        verdict = "Spam" if p >= cutoff else "Inbox"
        col.html(f'<div class="card {verdict.lower()}"><div class="name">{html.escape(name)}</div>'
                 f'<div class="word">{verdict}</div><div class="pct">{p:.1%} chance of spam</div></div>')
        up, down = word_effects(file, email)
        col.html(f'<div class="why">Words that pushed it toward spam</div>{chips(up, "up")}'
                 f'<div class="why">Words that pushed it toward inbox</div>{chips(down, "down")}')
    st.caption("The words under each card are the ones that changed that model's mind the most when we took them "
               "out of the email one at a time. A model sends an email to Spam when its spam probability is at or above its cutoff, which is 0.790 "
               "for Naive Bayes and 0.256 for the SVM. We picked each cutoff so about 1% of real 2002 email would "
               "be flagged.")
else:
    st.caption("Pick an example or type an email to see what each model does with it.")
