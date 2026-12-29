"""Group customers with k-means, using only what was known before the campaign."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["months_since_purchase", "log_past_spend", "bought_mens", "bought_womens", "new_customer"]
K = 5


def scaled(df: pd.DataFrame):
    # Without scaling, months (0-12) would outweigh the yes/no columns.
    return StandardScaler().fit_transform(df[FEATURES])


def compare_k(df: pd.DataFrame, options=range(2, 9)) -> list[dict]:
    x = scaled(df)
    rows = []
    for k in options:
        model = KMeans(k, n_init=10, random_state=42).fit(x)
        score = silhouette_score(x, model.labels_, sample_size=10_000, random_state=42)
        rows.append({"k": k, "silhouette": round(float(score), 3), "inertia": round(float(model.inertia_))})
    return rows


def add_segments(df: pd.DataFrame, k: int = K) -> pd.DataFrame:
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(scaled(df))
    # Number segments by past spend, so that segment 1 is always the highest-spending one.
    order = df.groupby(labels)["past_year_spend"].mean().sort_values(ascending=False).index
    names = {label: f"S{i}" for i, label in enumerate(order, start=1)}
    return df.assign(segment=pd.Series(labels, index=df.index).map(names))


def stability(df: pd.DataFrame, k: int = K) -> float:
    """Do different random starts find the same groups? 1.0 means identical."""
    x = scaled(df)
    first, second = (KMeans(k, n_init=10, random_state=seed).fit_predict(x) for seed in (1, 2))
    return round(float(adjusted_rand_score(first, second)), 3)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("segment")
        .agg(
            customers=("segment", "size"),
            past_year_spend=("past_year_spend", "mean"),
            months_since_purchase=("months_since_purchase", "mean"),
            bought_mens=("bought_mens", "mean"),
            bought_womens=("bought_womens", "mean"),
            new_customer=("new_customer", "mean"),
        )
        .round(3)
        .reset_index()
    )
