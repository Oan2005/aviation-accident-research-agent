from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Maps lower-cased source column names to Accident field names.
# Verified against FuzzyLabs/ntsb-accident-extraction (train split). That dataset has no
# aircraft make/model/category columns; aircraft type only appears inside the narratives.
COLUMN_ALIASES: dict[str, str] = {
    "ntsb_no": "ntsb_no",
    "ev_id": "ev_id",
    "ev_date": "event_date",
    "defining_phase": "phase_of_flight",
    "defining_event": "defining_event",
    "outcome_event": "outcome_event",
    "occurrences": "occurrences",
    "highest_injury": "highest_injury",
    "damage": "damage",
    "purpose_of_flight": "purpose_of_flight",
    "finding": "finding",
    "finding_code": "finding_code",
    "causes": "causes",
    "summary (accf)": "summary",
    "narrative (accp)": "narrative",
    "narrative": "narrative",
}


def normalize_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Rename CSV columns to Accident fields and drop anything unmapped."""
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key is None:
            continue
        field = COLUMN_ALIASES.get(key.strip().lower())
        if field:
            out[field] = value
    return out


class Accident(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ntsb_no: str = Field(min_length=3)
    ev_id: str | None = None
    event_date: date | None = None
    phase_of_flight: str | None = None  # phase of the defining event
    defining_event: str | None = None
    outcome_event: str | None = None
    # Full occurrence sequence, e.g. "Loss of control on ground [Landing]*; Runway excursion [Landing]"
    # (* marks the defining event).
    occurrences: str | None = None
    highest_injury: str | None = None
    damage: str | None = None
    purpose_of_flight: str | None = None
    finding: str | None = None  # NTSB primary finding (the main cause)
    finding_code: str | None = None
    causes: str | None = None  # all cause findings, "; "-separated
    # Filled later by the fine-tuned extractor (LoRA step), not by the source data.
    cause_category: str | None = None
    summary: str | None = None
    narrative: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @field_validator("occurrences", mode="before")
    @classmethod
    def flatten_occurrences(cls, value: Any) -> Any:
        if isinstance(value, list):
            return "; ".join(
                f"{o.get('event')} [{o.get('phase')}]" + ("*" if o.get("defining") else "")
                for o in value
                if isinstance(o, dict)
            ) or None
        return value

    @field_validator("causes", mode="before")
    @classmethod
    def flatten_causes(cls, value: Any) -> Any:
        if isinstance(value, list):
            return "; ".join(
                " - ".join(str(c.get(k)) for k in ("domain", "what", "who") if c.get(k))
                for c in value
                if isinstance(c, dict)
            ) or None
        return value

    @field_validator("event_date", mode="before")
    @classmethod
    def parse_event_date(cls, value: Any) -> date | None:
        if isinstance(value, datetime):  # check before date: datetime subclasses date
            return value.date()
        if value is None or isinstance(value, date):
            return value
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
            try:
                return datetime.strptime(str(value).strip(), fmt).date()
            except ValueError:
                continue
        return None  # unparseable dates should not drop the whole row


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class ToolStep(BaseModel):
    """One tool call the agent made, for showing its reasoning."""

    tool: str
    input: str


class AskResponse(BaseModel):
    answer: str
    cited_ntsb_numbers: list[str]
    steps: list[ToolStep] = []
