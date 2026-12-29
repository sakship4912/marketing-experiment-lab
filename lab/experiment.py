"""Measure the campaign: did the emails work, and are we sure?"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare, ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from lab.data import CONTROL, EMAILS, METRICS


def check_randomisation(df: pd.DataFrame) -> dict:
    """If the split were not random, a difference in results could have other causes."""
    sizes = df["email"].value_counts()
    p_values = {"group_sizes": chisquare(sizes).pvalue}
    for column in ("new_customer", "bought_mens", "bought_womens", "area", "channel"):
        p_values[column] = chi2_contingency(pd.crosstab(df[column], df["email"])).pvalue
    # Largest gap between group averages, in standard deviations. Under 0.1 is balanced.
    gaps = []
    for column in ("months_since_purchase", "log_past_spend"):
        means = df.groupby("email")[column].mean()
        gaps.append((means.max() - means.min()) / df[column].std())
    return {
        "customers": len(df),
        "group_sizes": sizes.to_dict(),
        "p_values": {k: round(float(v), 4) for k, v in p_values.items()},
        "largest_standardised_gap": round(float(max(gaps)), 4),
    }


def ab_test(df: pd.DataFrame, email: str, metric: str) -> dict:
    """Compare customers sent `email` with customers sent nothing."""
    if email not in EMAILS:
        raise ValueError(f"email must be one of {EMAILS}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    sent = df.loc[df["email"] == email, metric]
    control = df.loc[df["email"] == CONTROL, metric]
    if metric == "spend":
        # Welch's t-test: spend is skewed, but the groups are large and may differ in spread.
        test = ttest_ind(sent, control, equal_var=False)
        low, high = test.confidence_interval(0.95)
        p_value = test.pvalue
    else:
        wins, sizes = [sent.sum(), control.sum()], [len(sent), len(control)]
        p_value = proportions_ztest(wins, sizes)[1]
        low, high = confint_proportions_2indep(wins[0], sizes[0], wins[1], sizes[1])
    return {
        "email": email,
        "metric": metric,
        "sent_customers": len(sent),
        "control_customers": len(control),
        "sent_mean": float(sent.mean()),
        "control_mean": float(control.mean()),
        "lift": float(sent.mean() - control.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(p_value),
    }


def with_holm(tests: list[dict]) -> list[dict]:
    """Many tests find 'effects' by luck. Holm's correction raises the bar to allow for it."""
    adjusted = multipletests([t["p_value"] for t in tests], method="holm")[1]
    return [t | {"p_adjusted": float(p), "significant": bool(p < 0.05)} for t, p in zip(tests, adjusted)]


def campaign_results(df: pd.DataFrame) -> list[dict]:
    return with_holm([ab_test(df, email, metric) for email in EMAILS for metric in METRICS])


def segment_results(df: pd.DataFrame, metric: str = "visit") -> list[dict]:
    """The same test inside each customer segment."""
    tests = [
        {"segment": name} | ab_test(group, email, metric)
        for name, group in df.groupby("segment")
        for email in EMAILS
    ]
    return with_holm(tests)


def minimum_detectable_lift(base_rate: float, group_size: int) -> float:
    """Smallest lift that this group size finds 80% of the time at p < 0.05."""
    return float((1.96 + 0.84) * np.sqrt(2 * base_rate * (1 - base_rate) / group_size))
