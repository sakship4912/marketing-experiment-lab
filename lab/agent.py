"""A LangGraph agent that answers campaign questions from tool results.

    START -> model -> tools -> model -> ... -> check -> END

`check` refuses to pass on a number that no tool returned.
"""

import os
import re
import sys
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from lab.tools import TOOLS

REFUSAL = "I can't answer that from the campaign data."
UNVERIFIED = "I couldn't verify every number in my answer, so I'm not giving one."
MAX_TOOL_ROUNDS = 5

PROMPT = f"""You are a marketing analyst. You answer questions about one email campaign:
64,000 customers were randomly sent a men's email, a women's email or nothing.
- Get every number from a tool. Never estimate, and never do arithmetic yourself.
- For whether an email worked, use ab_test and give the lift, the 95% interval and whether it is significant.
- A difference between two shares is in percentage points, not percent.
- If the result is not significant, say the data does not show an effect. Do not say there is none.
- A difference between customers in run_sql is a pattern, not proof of a cause.
- If the tools cannot answer, reply exactly: {REFUSAL}
Answer in at most three sentences, for a marketing manager."""


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    retried: bool


def numbers(text: str) -> list[tuple[float, int]]:
    """Each number in the text with its decimal places. Skips names such as S1."""
    found = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?", text)
    return [(float(n.replace(",", "")), len(n.partition(".")[2])) for n in found]


def unsupported_numbers(answer: str, sources: list[str]) -> list[float]:
    """Numbers in the answer that match no source, allowing for rounding and percentages."""
    known = [value for text in sources for value, _ in numbers(text)]
    known += [value * 100 for value in known]

    def supported(value: float, places: int) -> bool:
        return any(abs(abs(value) - abs(k)) <= 0.5 * 10**-places + 1e-9 for k in known)

    return [value for value, places in numbers(answer) if not supported(value, places)]


def build(model):
    """`model` is any LangChain chat model that supports tool calling."""
    with_tools = model.bind_tools(TOOLS)

    def call_model(state: State) -> dict:
        return {"messages": [with_tools.invoke([SystemMessage(PROMPT), *state["messages"]])]}

    def after_model(state: State) -> str:
        if not state["messages"][-1].tool_calls:
            return "check"
        rounds = sum(bool(getattr(m, "tool_calls", None)) for m in state["messages"])
        return "tools" if rounds <= MAX_TOOL_ROUNDS else "give_up"

    def check(state: State) -> dict:
        answer = state["messages"][-1].text
        # The question counts as a source, so the answer may repeat a number from it.
        sources = [PROMPT, state["messages"][0].text]
        sources += [m.text for m in state["messages"] if isinstance(m, ToolMessage)]
        wrong = unsupported_numbers(answer, sources)
        if not wrong:
            return {}
        if state.get("retried"):
            return {"messages": [AIMessage(UNVERIFIED)]}
        note = f"These numbers are not in any tool result: {wrong}. Correct the answer or call a tool."
        return {"messages": [HumanMessage(note)], "retried": True}

    def after_check(state: State) -> str:
        return "model" if isinstance(state["messages"][-1], HumanMessage) else END

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graph.add_node("check", check)
    graph.add_node("give_up", lambda state: {"messages": [AIMessage(REFUSAL)]})
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model, ["tools", "check", "give_up"])
    graph.add_edge("tools", "model")
    graph.add_conditional_edges("check", after_check, ["model", END])
    graph.add_edge("give_up", END)
    return graph.compile()


def gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), temperature=0, timeout=60)


def ask(app, question: str) -> tuple[str, list[str]]:
    """The answer, and the names of the tools that were called."""
    messages = app.invoke({"messages": [HumanMessage(question)]})["messages"]
    return messages[-1].text, [m.name for m in messages if isinstance(m, ToolMessage)]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m lab.agent "Did the men\'s email increase visits?"')
    reply, used = ask(build(gemini()), " ".join(sys.argv[1:]))
    print(reply, f"\n[tools: {', '.join(used) or 'none'}]")
