"""Load NTSB accidents into SQLite (structured queries) and Chroma (narrative search).

Source: the Hugging Face dataset in settings.hf_dataset (default), or local CSVs in ./data
when HF_DATASET is empty.
    python -m app.ingest
"""

from __future__ import annotations

import csv
import logging
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import chromadb
from pydantic import ValidationError

from app.config import settings
from app.models import Accident, normalize_row

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("ingest")
csv.field_size_limit(10_000_000)  # narratives can be long

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
UPSERT_BATCH = 500


def read_narratives(path: Path) -> dict[str, str]:
    narratives: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        for raw in csv.DictReader(f):
            row = normalize_row(raw)
            ntsb_no = str(row.get("ntsb_no") or "").strip()
            text = str(row.get("narrative") or "").strip()
            if ntsb_no and text:
                narratives[ntsb_no] = text
    log.info("Read %d narratives from %s", len(narratives), path)
    return narratives


def iter_hf_rows(dataset: str, split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # imported lazily: only needed for the HF source

    log.info("Loading %s (split=%s) from Hugging Face", dataset, split)
    yield from load_dataset(dataset, split=split)


def iter_csv_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        yield from csv.DictReader(f)


def load_accidents(rows: Iterable[dict[str, Any]], narratives: dict[str, str]) -> list[Accident]:
    accidents: dict[str, Accident] = {}
    skipped = 0
    for raw in rows:
        row = normalize_row(raw)
        if not row.get("narrative"):
            row["narrative"] = narratives.get(str(row.get("ntsb_no") or "").strip())
        try:
            acc = Accident.model_validate(row)
        except ValidationError:
            skipped += 1
            continue
        accidents[acc.ntsb_no] = acc  # last row wins on duplicate NTSB numbers
    log.info("Loaded %d accidents, skipped %d invalid rows", len(accidents), skipped)
    return list(accidents.values())


def _to_db(value: object) -> object:
    return value.isoformat() if isinstance(value, date) else value


def write_sqlite(accidents: list[Accident], db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(Accident.model_fields)
    columns_sql = ", ".join(f"{name} TEXT" for name in fields)
    placeholders = ", ".join("?" for _ in fields)

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute("DROP TABLE IF EXISTS accidents")
            conn.execute(f"CREATE TABLE accidents ({columns_sql}, PRIMARY KEY (ntsb_no))")
            conn.executemany(
                f"INSERT OR REPLACE INTO accidents ({', '.join(fields)}) VALUES ({placeholders})",
                [tuple(_to_db(getattr(a, name)) for name in fields) for a in accidents],
            )
    finally:
        conn.close()
    log.info("Wrote %d rows to %s", len(accidents), db_path)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def index_narratives(accidents: list[Accident]) -> None:
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    # Uses Chroma's built-in local embedding model, so no embedding API is needed.
    collection = client.get_or_create_collection(settings.chroma_collection)

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, str]] = []
    for acc in accidents:
        text = acc.narrative or acc.summary
        if not text:
            continue
        for i, piece in enumerate(chunk_text(text)):
            ids.append(f"{acc.ntsb_no}-{i}")
            docs.append(piece)
            metas.append(
                {
                    "ntsb_no": acc.ntsb_no,
                    "event_date": acc.event_date.isoformat() if acc.event_date else "",
                }
            )

    for start in range(0, len(ids), UPSERT_BATCH):
        end = start + UPSERT_BATCH
        collection.upsert(ids=ids[start:end], documents=docs[start:end], metadatas=metas[start:end])
    log.info("Indexed %d narrative chunks in Chroma", len(ids))


def main() -> None:
    narratives: dict[str, str] = {}
    if settings.hf_dataset:
        rows = iter_hf_rows(settings.hf_dataset, settings.hf_split)
    else:
        if settings.narratives_path.exists():
            narratives = read_narratives(settings.narratives_path)
        rows = iter_csv_rows(settings.csv_path)
    accidents = load_accidents(rows, narratives)
    write_sqlite(accidents, settings.sqlite_path)
    index_narratives(accidents)


if __name__ == "__main__":
    main()
