import logging
import sqlite3
from contextlib import closing
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.agent import ask, build_agent
from app.config import settings
from app.models import Accident, AskRequest, AskResponse
from app.tools import _read_only_connection

logger = logging.getLogger("api")
app = FastAPI(title="Aviation Accident Research Agent", version="0.1.0")


@lru_cache(maxsize=1)
def get_agent():
    return build_agent()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    if not settings.llm_api_key:
        raise HTTPException(status_code=503, detail="LLM_API_KEY is not set")
    try:
        return ask(get_agent(), req.question)
    except Exception as exc:
        logger.exception("Agent call failed")
        raise HTTPException(status_code=502, detail="Agent call failed") from exc


@app.get("/accidents/{ntsb_no}", response_model=Accident)
def get_accident(ntsb_no: str) -> Accident:
    try:
        with closing(_read_only_connection()) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM accidents WHERE ntsb_no = ?", (ntsb_no.upper(),)).fetchone()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="Accident database is not available") from exc
    if row is None:
        raise HTTPException(status_code=404, detail=f"No accident with NTSB number {ntsb_no}")
    return Accident.model_validate(dict(row))
