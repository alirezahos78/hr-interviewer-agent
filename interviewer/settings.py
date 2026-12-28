"""Runtime settings, read from the environment or a local .env file.

The interviewer talks to a hosted chat model through an OpenAI-compatible
HTTP API. Which vendor sits behind that API is a deployment choice, so the
base URL, key, and model name all come from configuration rather than code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER_KEYS = {"", "your-api-key-here", "your-key-here", "..."}
PLACEHOLDER_URLS = {"", "https://api.example.com/v1"}
PLACEHOLDER_MODELS = {"", "your-model-name"}
PLACEHOLDER_EMBEDDING_MODELS = {"", "your-embedding-model"}


def _read_dotenv(path: Path) -> None:
    """Populate os.environ from KEY=value lines; real env vars take priority."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float
    mode: str  # "structured" (current design) or "baseline" (naive, for evals)
    # Optional: when set, retrieval is hybrid (BM25 + embedding cosine
    # similarity) through the same base URL and key; empty = BM25 only.
    embedding_model: str = ""

    @property
    def embeddings_enabled(self) -> bool:
        return self.embedding_model not in PLACEHOLDER_EMBEDDING_MODELS

    @property
    def has_key(self) -> bool:
        return self.api_key not in PLACEHOLDER_KEYS

    def masked_key(self) -> str:
        if not self.has_key:
            return "(missing)"
        return f"{self.api_key[:3]}...{self.api_key[-2:]}" if len(self.api_key) > 8 else "***"

    def require_key(self) -> None:
        missing = []
        if self.base_url in PLACEHOLDER_URLS:
            missing.append("LLM_BASE_URL")
        if self.model in PLACEHOLDER_MODELS:
            missing.append("LLM_MODEL")
        if not self.has_key:
            missing.append("LLM_API_KEY")
        if missing:
            raise RuntimeError(
                "API configuration incomplete: missing "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill in the base URL, "
                "model name, and API key from your provider (any "
                "OpenAI-compatible chat API works). The interviewer is "
                "API-based; every reply comes from that API."
            )


def load_settings() -> Settings:
    _read_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        base_url=os.getenv("LLM_BASE_URL", ""),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", ""),
        timeout_seconds=float(os.getenv("LLM_TIMEOUT", "60")),
        mode=os.getenv("INTERVIEW_MODE", "structured"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
    )
