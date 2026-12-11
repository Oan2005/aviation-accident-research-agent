import pytest

from app.agent import clean_answer


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("There were 65 fatal accidents in 2019. [sql_query]", "There were 65 fatal accidents in 2019."),
        ("There were 65 fatal accidents in 2019. [ ]", "There were 65 fatal accidents in 2019."),
        ("Initial climb had 27 fatal accidents【1】.", "Initial climb had 27 fatal accidents."),
        ("The airplane veered off [ERA20LA123].", "The airplane veered off [ERA20LA123]."),
        ("Two cases [ERA20LA123, CHI08FAMS1].", "Two cases [ERA20LA123, CHI08FAMS1]."),
        ("See [the NTSB site](https://www.ntsb.gov).", "See [the NTSB site](https://www.ntsb.gov)."),
    ],
)
def test_clean_answer(raw, expected):
    assert clean_answer(raw) == expected
