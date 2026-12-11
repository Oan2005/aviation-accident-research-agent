import logging
import sqlite3
import threading
from contextlib import closing
from functools import lru_cache

import openai
from fastapi import FastAPI, HTTPException

from app.agent import ask, build_agent
from app.config import settings
from app.models import Accident, AskRequest, AskResponse
from app.ratelimit import SlidingWindowLimiter
from app.tools import _read_only_connection

logger = logging.getLogger("api")
app = FastAPI(title="Aviation Accident Research Agent", version="0.1.0")


@lru_cache(maxsize=1)
def get_agent():
    return build_agent()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


ask_rate_limiter = SlidingWindowLimiter(max_calls=settings.ask_max_per_minute, window_s=60)
ask_slots = threading.BoundedSemaphore(settings.ask_max_concurrent)


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    if not settings.llm_api_key:
        raise HTTPException(status_code=503, detail="LLM_API_KEY is not set")

    wait_s = ask_rate_limiter.try_acquire()
    if wait_s:
        raise HTTPException(
            status_code=429,
            detail=f"Too many questions: the limit is {settings.ask_max_per_minute} per minute. "
            f"Please try again in {wait_s} seconds.",
            headers={"Retry-After": str(wait_s)},
        )
    # Queue behind any running question instead of calling the LLM in parallel.
    if not ask_slots.acquire(timeout=settings.ask_queue_timeout_s):
        raise HTTPException(
            status_code=503,
            detail="The agent is busy with other questions. Please try again shortly.",
            headers={"Retry-After": "30"},
        )
    try:
        return ask(get_agent(), req.question)
    except openai.RateLimitError as exc:
        logger.warning("LLM rate limit hit: %s", exc)
        raise HTTPException(
            status_code=429,
            detail="The LLM provider's rate limit was reached. Please wait a few seconds and try again.",
        ) from exc
    except Exception as exc:
        logger.exception("Agent call failed")
        raise HTTPException(status_code=502, detail="Agent call failed") from exc
    finally:
        ask_slots.release()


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
