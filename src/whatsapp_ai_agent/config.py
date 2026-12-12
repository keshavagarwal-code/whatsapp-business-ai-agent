"""Environment-based configuration. No secrets are hard-coded anywhere.

Copy ``.env.example`` to ``.env`` and fill in values. Every setting has a
safe default so the service runs (in mock-LLM demo mode) with no keys at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    whatsapp_verify_token: str = _env("WHATSAPP_VERIFY_TOKEN", "aurelia-verify-token")
    whatsapp_app_secret: str = _env("WHATSAPP_APP_SECRET", "")
    whatsapp_access_token: str = _env("WHATSAPP_ACCESS_TOKEN", "")
    whatsapp_phone_number_id: str = _env("WHATSAPP_PHONE_NUMBER_ID", "")
    openai_api_key: str = _env("OPENAI_API_KEY", "")
    openai_base_url: str = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name: str = _env("MODEL_NAME", "gpt-4o-mini")
    use_mock_llm: bool = _env("USE_MOCK_LLM", "true").lower() in {"1", "true", "yes"}
    max_reply_chars: int = int(_env("MAX_REPLY_CHARS", "1000") or 1000)
    low_confidence_threshold: float = float(_env("LOW_CONFIDENCE_THRESHOLD", "0.05") or 0.05)
    refund_approval_threshold: float = float(_env("REFUND_APPROVAL_THRESHOLD", "150") or 150)
    # NB: Path("") is truthy (it is "."), so the env-or-default must be explicit.
    data_dir: Path = (
        Path(_env("DATA_DIR", ""))
        if _env("DATA_DIR", "")
        else Path(__file__).resolve().parents[2] / "data"
    )

    @property
    def kb_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def orders_path(self) -> Path:
        return self.data_dir / "orders.json"


settings = Settings()
