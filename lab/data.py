"""Download the Hillstrom email experiment and add simple customer features."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
SHA256 = "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"
PATH = Path(__file__).resolve().parent.parent / "data" / "hillstrom.csv.gz"

CONTROL = "none"
EMAILS = ("mens", "womens")
METRICS = ("visit", "conversion", "spend")


def load() -> pd.DataFrame:
    """One row per customer. `email` is what they were randomly sent."""
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as reply:
            raw = reply.read()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("The downloaded file is not the version this project was written for")
        PATH.write_bytes(raw)
    return prepare(pd.read_csv(PATH))


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    names = {"Mens E-Mail": "mens", "Womens E-Mail": "womens", "No E-Mail": CONTROL}
    df = raw.rename(
        columns={
            "segment": "email",
            "mens": "bought_mens",
            "womens": "bought_womens",
            "newbie": "new_customer",
            "recency": "months_since_purchase",
            "history": "past_year_spend",
            "zip_code": "area",
        }
    ).drop(columns="history_segment")
    df["email"] = df["email"].map(names)
    df["area"] = df["area"].replace("Surburban", "Suburban")
    df["log_past_spend"] = np.log1p(df["past_year_spend"])
    return df
