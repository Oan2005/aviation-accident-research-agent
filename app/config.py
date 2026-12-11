from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM: any OpenAI-compatible endpoint. Defaults to Groq's free tier.
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-20b"

    # Source data. Set HF_DATASET= (empty) to read local CSVs from ./data instead.
    # Only the "train" split holds the flat accident table; "val"/"test" are
    # chat-format examples kept for the fine-tuning step.
    hf_dataset: str = "FuzzyLabs/ntsb-accident-extraction"
    hf_split: str = "train"
    csv_path: Path = Path("data/ntsb_full.csv")
    narratives_path: Path = Path("data/ntsb_narratives_full.csv")

    # Indexes
    sqlite_path: Path = Path("data/accidents.db")
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "ntsb_narratives"

    # Guardrails
    sql_row_limit: int = 50
    # /ask limits that protect the shared LLM quota (Groq free tier: 8k tokens/minute,
    # and one question uses roughly 2-7k tokens).
    ask_max_per_minute: int = 3
    ask_max_concurrent: int = 1
    ask_queue_timeout_s: float = 90.0


settings = Settings()
