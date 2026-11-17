import email
import tarfile
import urllib.request
from datetime import timezone
from email.policy import compat32
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "spamassassin"
OUT = ROOT / "data" / "processed" / "spamassassin_dates.csv"
URL = "https://spamassassin.apache.org/old/publiccorpus/"
ARCHIVES = [
    "20021010_easy_ham.tar.bz2",
    "20021010_hard_ham.tar.bz2",
    "20021010_spam.tar.bz2",
    "20030228_easy_ham.tar.bz2",
    "20030228_easy_ham_2.tar.bz2",
    "20030228_hard_ham.tar.bz2",
    "20030228_spam.tar.bz2",
    "20030228_spam_2.tar.bz2",
    "20050311_spam_2.tar.bz2",
]
EARLIEST = pd.Timestamp("1995-01-01")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        if not (RAW / name).exists():
            urllib.request.urlretrieve(URL + name, RAW / name)


def to_utc(raw):
    try:
        d = parsedate_to_datetime(str(raw).strip())
    except (TypeError, ValueError, IndexError):
        return None
    if d.tzinfo is not None:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return pd.Timestamp(d)


def sent_at(msg, release):
    # top received line is stamped by the receiving server, date header is set by the sender (often junk in spam)
    received = msg.get_all("Received") or []
    tries = [str(received[0]).rsplit(";", 1)[-1]] if received else []
    tries.append(msg.get("Date"))
    for raw in tries:
        d = to_utc(raw)
        if d is not None and EARLIEST <= d <= release:
            return d
    return pd.NaT


def build():
    download()
    rows = []
    for name in ARCHIVES:
        release = pd.Timestamp(name[:8]) + pd.Timedelta(days=1)
        with tarfile.open(RAW / name, "r:bz2") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                msg = email.message_from_bytes(tar.extractfile(m).read(), policy=compat32)
                rows.append({"original_id": f"{name}::{m.name}", "date": sent_at(msg, release)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    df = build()
    print(f"{df.date.notna().sum()} / {len(df)} dated, {df.date.min()} to {df.date.max()}")
