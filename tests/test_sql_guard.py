import pytest

from app.tools import is_safe_select


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT make, COUNT(*) FROM accidents GROUP BY make",
        "select ntsb_no from accidents where event_date >= '2020-01-01';",
    ],
)
def test_allows_single_select(sql):
    assert is_safe_select(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM accidents",
        "SELECT * FROM accidents; DROP TABLE accidents",
        "PRAGMA table_info(accidents)",
        "WITH x AS (SELECT 1) DELETE FROM accidents",
        "SELECT * FROM accidents WHERE make = 'x' OR 1=1; UPDATE accidents SET make='y'",
    ],
)
def test_rejects_writes_and_multiple_statements(sql):
    assert not is_safe_select(sql)


def test_tool_output_is_capped_with_a_note():
    import json

    from app.tools import MAX_TOOL_OUTPUT_CHARS, _capped_json

    rows = [{"ntsb_no": f"ERA20LA{i:03d}", "narrative": "x" * 300} for i in range(50)]
    out = _capped_json(rows)
    parsed = json.loads(out)
    assert len(out) <= MAX_TOOL_OUTPUT_CHARS + 200  # rows plus the truncation note
    assert "truncated" in parsed[-1]["note"]
    assert _capped_json(rows[:2]) == json.dumps(rows[:2])  # small results are untouched
