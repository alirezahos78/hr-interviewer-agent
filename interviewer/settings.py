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

    @property
    def has_key(self) -> bool:
        return self.api_key not in PLACEHOLDER_KEYS

    def masked_key(self) -> str:
        if not self.has_key:
            return "(missing)"
        return f"{self.api_key[:3]}...{self.api_key[-2:]}" if len(self.api_key) > 8 else "***"

    def require_key(self) -> None:
        if not self.has_key:
            raise RuntimeError(
                "No API key configured. Copy .env.example to .env and set "
                "LLM_API_KEY (plus LLM_BASE_URL / LLM_MODEL for your provider: "
                "AvalAI, Liara, TensorGrid, or OpenAI). The interviewer is "
                "API-based; every reply comes from that API."
            )


def load_settings() -> Settings:
    _read_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        base_url=os.getenv("LLM_BASE_URL") or "https://api.avalai.ir/v1",
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        timeout_seconds=float(os.getenv("LLM_TIMEOUT", "60")),
        mode=os.getenv("INTERVIEW_MODE", "structured"),
    )
