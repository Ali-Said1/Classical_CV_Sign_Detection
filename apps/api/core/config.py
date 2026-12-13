"""Configuration loader for local .env and Render environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_PATH = REPO_ROOT / ".env"
if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH, override=False)

API_KEY = (os.getenv("API_KEY") or "").strip()

if not API_KEY:
    raise RuntimeError("API_KEY is not configured")


def get_api_key() -> str:
    return os.environ.get("API_KEY", "").strip()


def get_model_path() -> Path:
    raw = os.environ.get("MODEL_PATH", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return REPO_ROOT / "model" / "model_bundle.joblib"
