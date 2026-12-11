from __future__ import annotations

import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from app.config import settings
from app.models import AskResponse, ToolStep
from app.tools import TOOLS

SYSTEM_PROMPT = """You are an aviation safety research assistant working from NTSB accident data.

Rules:
- Answer only from tool results. If the tools find nothing relevant, say so. Do not invent accidents or figures.
- Use sql_query for counts, filters and grouping. Use search_reports for what happened and why.
- Make at most 4 tool calls. If they don't answer the question, stop searching and say plainly what
  the data does and does not contain. "The data has no such cases" is a valid, useful answer.
- There is no aircraft make, model or manufacturer column. If you answer an aircraft-type question
  by matching names in narratives (for example narrative LIKE '%Cessna%'), say clearly that the
  figures are counts of narrative mentions, not an official manufacturer field, and that they can
  over- or under-count.
- Cite every accident you rely on by its NTSB number in square brackets, for example [ERA20LA123].
  Square brackets are only for NTSB numbers: never put tool names (such as sql_query) or other
  labels in brackets, and don't mention tool names in the answer. Counts and other aggregate
  answers need no citation.
- Keep answers short. State the limits of the data when they matter: it covers 2008-2020, is mostly
  general aviation, and has no aircraft make/model column (aircraft type appears only in narratives)."""

# NTSB numbers look like ERA20LA123: 3 letters, 2 digits, 2 letters, 3 more characters.
# The last three are usually digits, but a few are like CHI08FAMS1.
NTSB_NUMBER = re.compile(r"\b[A-Z]{3}\d{2}[A-Z]{2}[A-Z0-9]{3}\b")

# Small models add their own citation markers ("[sql_query]", "[ ]", "【1】"). Brackets are
# reserved for NTSB numbers, so anything else in brackets is stripped. Markdown links
# ("[text](url)") are left alone.
_FULLWIDTH_MARKER = re.compile(r"\s*【[^】]*】")
_BRACKETED = re.compile(r"\s*\[([^\[\]]*)\](?!\()")
_ONLY_NTSB_NUMBERS = re.compile(r"^\s*[A-Z]{3}\d{2}[A-Z]{2}[A-Z0-9]{3}(\s*[,;]\s*[A-Z]{3}\d{2}[A-Z]{2}[A-Z0-9]{3})*\s*$")


def clean_answer(text: str) -> str:
    text = _FULLWIDTH_MARKER.sub("", text)
    text = _BRACKETED.sub(lambda m: m.group(0) if _ONLY_NTSB_NUMBERS.match(m.group(1)) else "", text)
    return text.strip()


def build_agent() -> Any:
    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
        max_retries=5,  # rides out short rate-limit waits ("try again in 3s") on free tiers
    )
    return create_agent(llm, TOOLS, system_prompt=SYSTEM_PROMPT)


def _text_of(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


RECURSION_LIMIT = 12  # graph steps; about 5 tool calls
NO_CONCLUSION = (
    "I couldn't reach a conclusive answer from the NTSB data within the allowed number of steps. "
    "The data may not cover this (it spans 2008-2020, is mostly general aviation, and has no "
    "aircraft make/model column). Try a narrower question."
)


def ask(agent: Any, question: str) -> AskResponse:
    try:
        result = agent.invoke(
            {"messages": [("user", question)]},
            config={"recursion_limit": RECURSION_LIMIT},
        )
    except GraphRecursionError:
        return AskResponse(answer=NO_CONCLUSION, cited_ntsb_numbers=[])
    answer = clean_answer(_text_of(result["messages"][-1]))
    cited = sorted(set(NTSB_NUMBER.findall(answer)))
    return AskResponse(answer=answer, cited_ntsb_numbers=cited, steps=_tool_steps(result["messages"]))


def _tool_steps(messages: list[Any]) -> list[ToolStep]:
    steps: list[ToolStep] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            args = call.get("args") or {}
            # Show the main argument (the SQL or search text) rather than the raw dict.
            text = args.get("query") if isinstance(args.get("query"), str) else str(args)
            steps.append(ToolStep(tool=call.get("name", "?"), input=text))
    return steps
