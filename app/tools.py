from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from typing import Any

import chromadb
from langchain_core.tools import tool

from app.config import settings

EXCERPT_CHARS = 300
# Every tool result goes back into the LLM's context. Free LLM tiers have small per-minute
# token budgets (Groq: 8k TPM), so each result is capped at roughly 1k tokens.
MAX_TOOL_OUTPUT_CHARS = 4000
_collection: Any = None

_STARTS_WITH_SELECT = re.compile(r"^\s*select\b", re.IGNORECASE)
_FORBIDDEN_WORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|truncate|vacuum|reindex)\b",
    re.IGNORECASE,
)


def is_safe_select(sql: str) -> bool:
    """Allow one read-only SELECT statement. Conservative on purpose."""
    body = sql.strip().rstrip(";").strip()
    if ";" in body:
        return False
    if not _STARTS_WITH_SELECT.match(body):
        return False
    if _FORBIDDEN_WORDS.search(body):
        return False
    return True


def _read_only_connection() -> sqlite3.Connection:
    # mode=ro makes SQLite refuse writes even if the guard above is bypassed.
    return sqlite3.connect(f"file:{settings.sqlite_path}?mode=ro", uri=True)


def _shorten_strings(row: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (v[:EXCERPT_CHARS] + "…" if isinstance(v, str) and len(v) > EXCERPT_CHARS else v)
        for k, v in row.items()
    }


@tool
def sql_query(query: str) -> str:
    """Run one read-only SQLite SELECT on the 'accidents' table and return up to 50 rows as JSON.

    Columns (all TEXT):
      ntsb_no, ev_id, event_date ('YYYY-MM-DD'; data covers 2008-2020),
      phase_of_flight (phase of the defining event, e.g. 'Landing-flare/touchdown'),
      defining_event (e.g. 'Loss of control on ground'), outcome_event (e.g. 'Runway excursion'),
      occurrences (whole sequence, e.g. 'Loss of control on ground [Landing]*; Runway excursion [Landing]'),
      highest_injury ('Fatal', 'Serious', 'Minor', or NULL), damage ('Substantial', 'Destroyed', ...),
      purpose_of_flight, finding (primary NTSB cause finding), finding_code, causes (all cause
      findings, '; '-separated), cause_category, summary, narrative (long values are shortened).
    There are NO aircraft make/model/category columns: to filter by aircraft type use
    narrative LIKE '%Embraer%' or search_reports. Use LIKE for event/phase text, e.g.
    occurrences LIKE '%Runway excursion%'.
    Use this for counts, filters and grouping. Use search_reports to find out what happened
    in accidents or why.
    """
    if not is_safe_select(query):
        return json.dumps({"error": "Only a single SELECT statement on the accidents table is allowed."})
    body = query.strip().rstrip(";")
    try:
        with closing(_read_only_connection()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(f"SELECT * FROM ({body}) LIMIT {settings.sql_row_limit}").fetchall()
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})
    return _capped_json([_shorten_strings(dict(r)) for r in rows])


def _capped_json(items: list[dict[str, Any]]) -> str:
    """Serialize as many items as fit in MAX_TOOL_OUTPUT_CHARS and say when some were dropped."""
    kept: list[dict[str, Any]] = []
    size = 2
    for item in items:
        size += len(json.dumps(item, default=str)) + 2
        if size > MAX_TOOL_OUTPUT_CHARS and kept:
            note = {"note": f"Output truncated: showing {len(kept)} of {len(items)} rows. Use aggregation or narrower columns instead of SELECT *."}
            return json.dumps(kept + [note], default=str)
        kept.append(item)
    return json.dumps(kept, default=str)


def _get_collection() -> Any:
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        _collection = client.get_or_create_collection(settings.chroma_collection)
    return _collection


@tool
def search_reports(query: str, k: int = 5) -> str:
    """Semantic search over NTSB accident narratives. Returns the k most relevant excerpts as JSON,
    each with its ntsb_no and event_date.
    Use this to find out what happened or why. Cite the ntsb_no of every excerpt you rely on.
    """
    k = max(1, min(k, 10))
    try:
        result = _get_collection().query(query_texts=[query], n_results=k)
    except Exception as exc:  # Chroma raises on missing index or bad query
        return json.dumps({"error": f"Search failed: {exc}"})
    hits = [
        {
            "ntsb_no": meta.get("ntsb_no"),
            "event_date": meta.get("event_date"),
            "excerpt": doc[: EXCERPT_CHARS * 2],
        }
        for doc, meta in zip(result["documents"][0], result["metadatas"][0])
    ]
    return _capped_json(hits)


TOOLS = [sql_query, search_reports]
