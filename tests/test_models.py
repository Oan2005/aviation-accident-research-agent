from datetime import date

from app.agent import NTSB_NUMBER
from app.models import Accident, normalize_row


def test_normalize_maps_known_columns_and_drops_unknown():
    raw = {
        "NTSB_NO": " ERA20LA123 ",
        "EV_DATE": "2020-03-04",
        "DAMAGE": "Substantial",
        "UNKNOWN_COL": "ignored",
        "NARRATIVE": "  Engine failed. ",
    }
    acc = Accident.model_validate(normalize_row(raw))
    assert acc.ntsb_no == "ERA20LA123"
    assert acc.event_date == date(2020, 3, 4)
    assert acc.damage == "Substantial"
    assert acc.narrative == "Engine failed."


def test_hugging_face_row_shape():
    # Shape of a FuzzyLabs/ntsb-accident-extraction train row (trimmed).
    raw = {
        "ntsb_no": "DFW08CA054",
        "ev_date": "2008-01-01 00:00:00",
        "narrative (accp)": "The private pilot was conducting a touch-and-go...",
        "summary (accf)": "Summary text.",
        "defining_phase": "Landing-flare/touchdown",
        "outcome_event": "Runway excursion",
        "occurrences": [
            {"event": "Loss of control on ground", "phase": "Landing-flare/touchdown", "defining": True},
            {"event": "Runway excursion", "phase": "Landing", "defining": False},
        ],
        "causes": [{"domain": "Aircraft", "what": "Directional control", "who": "Not attained/maintained"}],
        "highest_injury": None,
    }
    acc = Accident.model_validate(normalize_row(raw))
    assert acc.event_date == date(2008, 1, 1)
    assert acc.phase_of_flight == "Landing-flare/touchdown"
    assert acc.occurrences == (
        "Loss of control on ground [Landing-flare/touchdown]*; Runway excursion [Landing]"
    )
    assert acc.causes == "Aircraft - Directional control - Not attained/maintained"
    assert acc.narrative.startswith("The private pilot")
    assert acc.summary == "Summary text."


def test_unparseable_date_becomes_none_instead_of_dropping_row():
    acc = Accident.model_validate({"ntsb_no": "ABC1", "event_date": "sometime"})
    assert acc.event_date is None


def test_blank_strings_become_none():
    acc = Accident.model_validate({"ntsb_no": "ABC1", "damage": "   "})
    assert acc.damage is None


def test_ntsb_number_regex_matches_real_formats():
    text = "See [ERA20LA123], [DFW08CA054] and [CHI08FAMS1]; not N1568J or ERA20LA12."
    assert NTSB_NUMBER.findall(text) == ["ERA20LA123", "DFW08CA054", "CHI08FAMS1"]
