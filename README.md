# ✈️ Aviation Accident Research Agent

**Ask plain-English questions about NTSB aviation accidents and get sourced answers in seconds.**

An AI research agent over 9,693 U.S. aviation accident investigations (2008–2020) from the National
Transportation Safety Board. For each question, the agent decides whether it needs **structured
analysis** (SQL over coded investigation data) or **narrative understanding** (semantic search over
investigators' reports), or both. Its answers cite the NTSB case numbers they rely on.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-FF6F61)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)

---

## Why this matters for aviation

Every NTSB investigation produces two kinds of knowledge. One is **coded data**: phase of flight,
occurrence sequence, damage, injuries, findings. The other is **narrative**: the investigator's account
of what happened and why. Safety work needs both, but the tools that serve them are usually separate.
Database queries can't read narratives, and keyword search can't count or group.

This agent combines them behind one question box:

| Who | How it helps |
|---|---|
| **Safety analysts & SMS teams** (airlines, Part 135 operators, flight schools) | Spot recurring hazards quickly. Example: *"What findings dominate runway excursions since 2015?"* gives counts, then example cases to read. This supports hazard identification in a Safety Management System. |
| **Flight instructors & training departments** | Build lessons from real accidents. Example: *"What typically happens in fuel exhaustion accidents?"* returns representative cases with NTSB numbers for debriefs and ground school. |
| **Investigators & researchers** | Find precedent cases by meaning, not exact wording. A search for "lost directional control in a gusty crosswind" finds reports phrased many different ways. |
| **Insurers, lessors & regulators** | Get quick, sourced answers on accident patterns by phase of flight, purpose of flight, damage and injury severity. |

**Built to be trusted.** The agent answers only from tool results and cites case numbers you can
check. It states the limits of the data instead of guessing. In validation testing, it flagged questions
the data can't answer (years after 2020, aircraft manufacturers, regional jets) instead of inventing
causes, and it refused requests to delete data. Even if it tried, it cannot modify the database.

> ⚠️ This is a research aid, not an operational or certified safety tool. Always verify findings against
> the official NTSB reports before using them in safety decisions.

---

## How it works

```mermaid
flowchart LR
    U[User<br/>Streamlit UI / REST] -->|POST /ask| API[FastAPI]
    API --> A{ReAct agent<br/>LangChain create_agent<br/>Groq LLM}
    A -->|counts, filters, grouping| SQL[sql_query tool]
    A -->|what happened & why| RAG[search_reports tool]
    SQL --> DB[(SQLite<br/>read-only)]
    RAG --> VS[(Chroma<br/>narrative embeddings)]
    A -->|answer + cited NTSB numbers + tool trace| API
```

1. **Ingestion** (`app/ingest.py`) loads the dataset from Hugging Face, validates every record with
   Pydantic, writes a structured **SQLite** table, and splits narratives into overlapping chunks that
   are embedded into **Chroma** (local all-MiniLM-L6-v2, so no embedding API cost).
2. **The agent** (`app/agent.py`) is a ReAct loop. It reasons about the question, calls one or more
   tools, reads the results and repeats until it can answer.
3. **Two tools** (`app/tools.py`):
   - `sql_query` runs one read-only `SELECT`. It's protected by a statement guard, a read-only SQLite
     connection (`mode=ro`) and a row limit.
   - `search_reports` runs semantic search over investigation narratives and returns excerpts with
     their NTSB numbers.
4. **Answer post-processing** extracts cited NTSB numbers and strips model artifacts (such as stray
   citation markers), so the response is clean and machine-readable.

### Example

> **Q:** How many accidents in 2019 were fatal?
>
> **A:** 65 accidents in 2019 were fatal.
>
> *Agent trace (SQL written by the agent):*
> `SELECT COUNT(*) as cnt FROM accidents WHERE event_date BETWEEN '2019-01-01' AND '2019-12-31' AND highest_injury='Fatal';`

> **Q:** How many accidents since 2015 involved a runway excursion, and what were the most common primary findings?
>
> **A:** Since 2015, 871 accidents involved a runway excursion. The most common primary findings were
> loss of directional control (331), pilot aircraft control (298), and student pilot aircraft control (56).

---

## Features

- 🧠 **Tool-routing agent** that chooses SQL, semantic search, or both, for each question
- 📚 **RAG over ~9.7k investigation narratives** with NTSB-number citations
- 🔒 **Defense-in-depth SQL safety**: single-`SELECT` guard, read-only connection, row limit
- 🚦 **Quota protection**: a global rate limit and concurrency limit on `/ask`, capped tool outputs, a
  tool-call budget and automatic retries, so a burst of questions can't exhaust the LLM provider's quota
- ✅ **Pydantic validation** of all ingested records and API payloads
- 🔍 **Transparent reasoning**: every response includes the tool calls the agent made
- 🖥️ **Streamlit UI** with a tool-call trace and expandable accident cards for each cited case
- 🔁 **Provider-agnostic LLM**: any OpenAI-compatible endpoint (default: Groq free tier, `openai/gpt-oss-20b`)

---

## Quickstart

**Requirements:** Python 3.11+ and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Oan2005/aviation-accident-research-agent.git
cd aviation-accident-research-agent

python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env              # then set LLM_API_KEY
```

**1. Build the indexes** (downloads the dataset and the embedding model on first run):

```bash
python -m app.ingest
```

**2. Start the API:**

```bash
uvicorn app.main:app --port 8000
```

**3. Start the UI** (second terminal):

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501. The interactive API docs are at http://127.0.0.1:8000/docs.

### API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | `{"question": "..."}` → `{answer, cited_ntsb_numbers, steps}` |
| `GET` | `/accidents/{ntsb_no}` | Full record for one accident |
| `GET` | `/health` | Liveness check |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which phase of flight had the most fatal accidents in 2018?"}'
```

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | (none) | API key for the LLM provider |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model name |
| `HF_DATASET` | `FuzzyLabs/ntsb-accident-extraction` | Leave empty to load local CSVs from `./data` |
| `ASK_MAX_PER_MINUTE` | `3` | Questions per minute (all clients); extra requests get `429` with `Retry-After` |
| `ASK_MAX_CONCURRENT` | `1` | Agent runs at once; others queue |
| `ASK_QUEUE_TIMEOUT_S` | `90` | How long a queued question waits before a `503` |
| `AGENT_API_URL` | `http://127.0.0.1:8000` | Where the Streamlit UI finds the API |

---

## Data

[`FuzzyLabs/ntsb-accident-extraction`](https://huggingface.co/datasets/FuzzyLabs/ntsb-accident-extraction)
(CC0) is derived from the official NTSB aviation accident database (`avall.mdb`).

- **9,693 accidents**, Jan 2008 – Sep 2020, mostly general aviation
- Coded fields: occurrence sequence, defining event and phase, injury severity, damage, purpose of
  flight, and NTSB cause findings with codes
- Full investigator narratives

**Known limits:** there are no aircraft make/model/category columns (aircraft type appears only in
narratives), and coverage ends in 2020. The agent is instructed to state these limits when they affect
an answer.

---

## Testing & validation

```bash
pytest
```

The 25 unit tests cover the SQL write guard, rate limiting, tool-output caps, record normalization, NTSB-number
extraction, answer cleanup, the step-limit fallback, tool-trace extraction and the API endpoints.

The agent was also checked by hand against a 15-question validation set. Expected answers were computed
directly from the database. The set covers exact counts (SQL routing), narrative questions (RAG
routing and citations), and honesty checks: questions outside the data's coverage, missing columns,
and write attempts, which the agent must refuse or flag instead of answering.

---

## Project structure

```
app/
  config.py     settings (pydantic-settings, .env)
  models.py     Accident schema, column mapping, request/response models
  ingest.py     Hugging Face / CSV → SQLite + Chroma
  ratelimit.py  sliding-window limiter protecting the LLM quota
  tools.py      sql_query and search_reports agent tools
  agent.py      ReAct agent, system prompt, citation extraction
  main.py       FastAPI app
ui/
  streamlit_app.py
tests/
```

---

## Roadmap

- [ ] **Fine-tuned cause extractor**: LoRA fine-tune a small open model on the dataset's train/val/test
      extraction splits to produce structured findings from raw narratives, and fill `cause_category`
- [ ] **Automated evaluation** of the validation set, with a pass/fail report
- [ ] **Aircraft make/model** by joining the official NTSB aircraft table
- [ ] Metadata filters (date, phase) inside vector search

---

## Acknowledgements

Accident data: U.S. National Transportation Safety Board, via the
[FuzzyLabs](https://huggingface.co/FuzzyLabs) Hugging Face dataset.
Built with LangChain, FastAPI, Chroma, Streamlit, and Groq.
