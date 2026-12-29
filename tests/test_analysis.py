import numpy as np
import pandas as pd
import pytest

from lab import experiment, segments, targeting


def fake_customers(n=12_000, mens_effect=0.10, seed=0):
    """Customers where only the men's email works, so the right answer is known."""
    rng = np.random.default_rng(seed)
    email = rng.choice(["none", "mens", "womens"], n)
    visit = (rng.random(n) < 0.10 + mens_effect * (email == "mens")).astype(int)
    conversion = visit * (rng.random(n) < 0.3)
    history = rng.gamma(2, 120, n)
    return pd.DataFrame(
        {
            "email": email,
            "months_since_purchase": rng.integers(1, 13, n),
            "past_year_spend": history,
            "log_past_spend": np.log1p(history),
            "bought_mens": rng.integers(0, 2, n),
            "bought_womens": rng.integers(0, 2, n),
            "new_customer": rng.integers(0, 2, n),
            "area": rng.choice(["Urban", "Rural"], n),
            "channel": rng.choice(["Web", "Phone"], n),
            "visit": visit,
            "conversion": conversion.astype(int),
            "spend": conversion * rng.gamma(2, 50, n),
        }
    )


def test_intervals_contain_the_planted_effect_about_95_percent_of_the_time():
    hits = {"mens": 0, "womens": 0}
    for seed in range(100):
        df = fake_customers(3000, seed=seed)
        for email, truth in (("mens", 0.10), ("womens", 0.0)):
            result = experiment.ab_test(df, email, "visit")
            hits[email] += result["ci_low"] < truth < result["ci_high"]
    assert all(88 <= count <= 100 for count in hits.values()), hits


def test_holm_never_makes_a_result_look_stronger():
    for row in experiment.campaign_results(fake_customers()):
        assert row["p_adjusted"] >= row["p_value"]


def test_unknown_email_is_refused():
    with pytest.raises(ValueError):
        experiment.ab_test(fake_customers(300), "kids", "visit")


def test_a_broken_split_is_noticed():
    df = fake_customers()
    lopsided = df.drop(df[df["email"] == "mens"].index[:1500])
    assert experiment.check_randomisation(df)["p_values"]["group_sizes"] > 0.01
    assert experiment.check_randomisation(lopsided)["p_values"]["group_sizes"] < 0.001


def test_segments_are_numbered_by_past_spend_and_ignore_results():
    df = fake_customers()
    first = segments.add_segments(df)
    spend = first.groupby("segment")["past_year_spend"].mean()
    assert spend.is_monotonic_decreasing
    changed = segments.add_segments(df.assign(visit=0, conversion=0, spend=0))
    assert (first["segment"] == changed["segment"]).all()


def test_policy_value_matches_the_group_average_for_one_email():
    df = fake_customers()
    estimate = targeting.policy_value(df, np.full(len(df), "mens")).mean()
    assert estimate == pytest.approx(df.loc[df["email"] == "mens", "visit"].mean())


def test_targeting_does_not_claim_a_gain_when_one_email_is_best():
    result = targeting.evaluate(fake_customers(), draws=200)
    assert result["visit"]["model_vs_mens_for_all"]["ci_low"] <= 0
    assert result["visit"]["average"]["mens"] > result["visit"]["average"]["none"]
