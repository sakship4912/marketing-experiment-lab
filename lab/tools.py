"""What the agent may do: four read-only tools over the campaign data."""

import json
from functools import lru_cache
from typing import Literal

import duckdb
from langchain_core.tools import tool

from lab import experiment, segments, targeting
from lab.data import load

MAX_ROWS = 50


@lru_cache
def customers():
    return segments.add_segments(load())


@lru_cache
def targeting_results() -> dict:
    return targeting.evaluate(customers())


def rounded(row: dict) -> dict:
    return {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in row.items()}


@tool
def ab_test(
    email: Literal["mens", "womens"],
    metric: Literal["visit", "conversion", "spend"],
    segment: Literal["all", "S1", "S2", "S3", "S4", "S5"] = "all",
) -> str:
    """Lift from an email against customers sent nothing, with a 95% interval and p-value.

    visit and conversion are shares of customers (0.18 means 18%). spend is dollars per customer.
    """
    if segment == "all":
        rows = experiment.campaign_results(customers())
    else:
        rows = [r for r in experiment.segment_results(customers(), metric) if r["segment"] == segment]
    return json.dumps(rounded(next(r for r in rows if r["email"] == email and r["metric"] == metric)))


@tool
def describe_segments() -> str:
    """Size and profile of the five k-means customer segments, S1 to S5."""
    return json.dumps([rounded(r) for r in segments.profile(customers()).to_dict("records")])


@tool
def compare_targeting() -> str:
    """Visit rate and dollars spent per customer if everyone got one email, or an email chosen per customer."""
    return json.dumps(targeting_results())


@tool
def run_sql(query: str) -> str:
    """Run one DuckDB SELECT on the table `customers`, one row per customer.

    Columns: email ('mens', 'womens', 'none'), segment ('S1' to 'S5'), months_since_purchase,
    past_year_spend, bought_mens, bought_womens, new_customer, area ('Urban', 'Suburban',
    'Rural'), channel ('Web', 'Phone', 'Multichannel'), visit, conversion, spend.
    visit, conversion and spend are results from the two weeks after the campaign.
    """
    with duckdb.connect() as db:
        db.register("source", customers())
        db.execute("CREATE TABLE customers AS SELECT * FROM source")
        db.unregister("source")
        # The query comes from a model, so it may not touch files, the network or settings.
        db.execute("SET enable_external_access = false; SET python_enable_replacements = false")
        db.execute("SET lock_configuration = true")
        statements = duckdb.extract_statements(query)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only a single SELECT is allowed")
        result = db.execute(query)
        names = [column[0] for column in result.description]
        rows = [rounded(dict(zip(names, row))) for row in result.fetchmany(MAX_ROWS)]
    return json.dumps(rows, default=str)


TOOLS = [ab_test, describe_segments, compare_targeting, run_sql]
