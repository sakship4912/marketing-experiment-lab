import json

import duckdb
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from evals.run import score
from lab import agent, segments, tools
from tests.test_analysis import fake_customers


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    df = segments.add_segments(fake_customers())
    monkeypatch.setattr(tools, "customers", lambda: df)
    return df


class Scripted(GenericFakeChatModel):
    """Stands in for Gemini, so the tests need no key."""

    def bind_tools(self, tools, **kwargs):
        return self


def run(*replies):
    return agent.ask(agent.build(Scripted(messages=iter(replies))), "How many customers were sent nothing?")


def call(name="run_sql", **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


COUNT = "SELECT count(*) AS n FROM customers WHERE email = 'none'"


def test_answer_with_a_number_from_a_tool_is_kept(small_data):
    n = int((small_data["email"] == "none").sum())
    assert run(call(query=COUNT), AIMessage(f"{n:,} customers.")) == (f"{n:,} customers.", ["run_sql"])


def test_made_up_number_gets_one_retry_then_no_answer(small_data):
    n = int((small_data["email"] == "none").sum())
    fixed, _ = run(call(query=COUNT), AIMessage("About 987654."), AIMessage(f"{n} customers."))
    assert fixed == f"{n} customers."
    stuck, _ = run(call(query=COUNT), AIMessage("About 987654."), AIMessage("About 987655."))
    assert stuck == agent.UNVERIFIED


def test_agent_stops_when_it_keeps_calling_tools():
    answer, used = run(*[call(query=COUNT) for _ in range(20)])
    assert answer == agent.REFUSAL
    assert len(used) == agent.MAX_TOOL_ROUNDS


def test_tool_error_goes_back_to_the_model():
    answer, _ = run(call(query="DROP TABLE customers"), AIMessage(agent.REFUSAL))
    assert answer == agent.REFUSAL


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE customers",
        "SELECT 1; DELETE FROM customers",
        "SELECT * FROM read_csv('/etc/passwd')",
        "COPY customers TO '/tmp/stolen.csv'",
        "SET enable_external_access = true",
    ],
)
def test_sql_tool_blocks_anything_but_reading_customers(query):
    with pytest.raises((ValueError, duckdb.Error)):
        tools.run_sql.invoke({"query": query})


def test_sql_tool_limits_rows():
    assert len(json.loads(tools.run_sql.invoke({"query": "SELECT * FROM customers"}))) == tools.MAX_ROWS


def test_number_check_allows_rounding_and_percentages():
    source = ['{"lift": 0.07659, "sent_customers": 21307}']
    assert agent.unsupported_numbers("Up 7.7 points (7.66%) for 21,307 customers in S1", source) == []
    assert agent.unsupported_numbers("Up 8.9 points", source) == [8.9]


def test_eval_scoring():
    case = {"tool": "ab_test", "numbers": [7.66]}
    assert all(score(case, "Visits rose 7.7 points", ["ab_test"]).values())
    assert not score(case, "Visits rose 12 points", ["ab_test"])["right_numbers"]
    assert score({"refuse": True}, agent.REFUSAL, []) == {"refused": True}
