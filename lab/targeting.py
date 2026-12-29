"""Choose an email per customer, and check whether that beats one email for everyone."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from lab.data import CONTROL, EMAILS

NUMBERS = ["months_since_purchase", "log_past_spend", "bought_mens", "bought_womens", "new_customer"]
GROUPS = (CONTROL, *EMAILS)


def inputs(df: pd.DataFrame) -> pd.DataFrame:
    text = pd.get_dummies(df[["area", "channel"]], dtype=int)
    return pd.concat([df[NUMBERS], text], axis=1)


def policy_value(df: pd.DataFrame, choice: np.ndarray, metric: str = "visit") -> np.ndarray:
    """What each customer adds to the average result if everyone got `choice`.

    Emails were random, so customers who happened to be sent the choice stand in for all
    customers. Dividing by the share sent each email corrects for the ones left out.
    """
    share = df["email"].map(df["email"].value_counts(normalize=True)).to_numpy()
    matched = df["email"].to_numpy() == choice
    return np.where(matched, df[metric].to_numpy() / share, 0.0)


def evaluate(df: pd.DataFrame, seed: int = 42, draws: int = 2000) -> dict:
    train, test = train_test_split(df, test_size=0.5, random_state=seed, stratify=df["email"])
    x_test = inputs(test)
    # One model per group: the chance of a visit after the men's email, women's email or none.
    chance = {}
    for group in GROUPS:
        rows = train[train["email"] == group]
        model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=seed)
        chance[group] = model.fit(inputs(rows), rows["visit"]).predict_proba(x_test)[:, 1]
    best = np.array(EMAILS)[np.argmax([chance[e] for e in EMAILS], axis=0)]
    # A simple rule that anyone can explain: match the email to what the customer has bought.
    rule = np.where((test["bought_womens"] == 1) & (test["bought_mens"] == 0), "womens", "mens")

    choices = {name: np.full(len(test), name) for name in GROUPS} | {"model": best, "rule": rule}
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(test), len(test)) for _ in range(draws)]

    def score(metric: str) -> dict:
        values = {name: policy_value(test, choice, metric) for name, choice in choices.items()}

        def gain(name: str) -> dict:
            gap = values[name] - values["mens"]
            low, high = np.percentile([gap[s].mean() for s in samples], [2.5, 97.5])
            return {"gain": round(float(gap.mean()), 4), "ci_low": round(float(low), 4), "ci_high": round(float(high), 4)}

        return {
            "average": {name: round(float(v.mean()), 4) for name, v in values.items()},
            "model_vs_mens_for_all": gain("model"),
            "rule_vs_mens_for_all": gain("rule"),
        }

    return {
        "test_customers": len(test),
        "visit": score("visit"),
        "spend": score("spend"),
        "model_sends_womens_to": round(float((best == "womens").mean()), 4),
        "rule_sends_womens_to": round(float((rule == "womens").mean()), 4),
    }
