import sqlite3

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import _tool_steps
from app.config import settings
from app.main import app


def test_tool_steps_extracts_sql_and_search_inputs():
    messages = [
        AIMessage(content="", tool_calls=[{"name": "sql_query", "args": {"query": "SELECT 1"}, "id": "a"}]),
        ToolMessage(content="[]", tool_call_id="a"),
        AIMessage(content="", tool_calls=[{"name": "search_reports", "args": {"query": "crosswind", "k": 5}, "id": "b"}]),
        AIMessage(content="done"),
    ]
    steps = _tool_steps(messages)
    assert [(s.tool, s.input) for s in steps] == [("sql_query", "SELECT 1"), ("search_reports", "crosswind")]


def test_get_accident(tmp_path, monkeypatch):
    db = tmp_path / "accidents.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE accidents (ntsb_no TEXT, event_date TEXT, damage TEXT)")
        conn.execute("INSERT INTO accidents VALUES ('ERA20LA123', '2020-03-04', 'Substantial')")
    monkeypatch.setattr(settings, "sqlite_path", db)
    client = TestClient(app)

    ok = client.get("/accidents/era20la123")
    assert ok.status_code == 200
    assert ok.json()["damage"] == "Substantial"
    assert client.get("/accidents/XXX00XX000").status_code == 404
