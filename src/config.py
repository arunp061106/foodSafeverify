"""Configuration and regulatory reference limits for FoodSafe Verify."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

_raw_db = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'foodsafe_verify.db').as_posix()}")
if _raw_db.startswith("postgres://"):
    _raw_db = _raw_db.replace("postgres://", "postgresql+psycopg2://", 1)
elif _raw_db.startswith("postgresql://"):
    _raw_db = _raw_db.replace("postgresql://", "postgresql+psycopg2://", 1)
DATABASE_URL = _raw_db
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
ALLOWED_REPORT_EXTENSIONS = {".csv", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".txt", ".json"}
ALLOWED_REPORT_MIME_TYPES = {
    "text/csv",
    "application/csv",
    "text/plain",
    "application/json",
    "image/png",
    "image/jpeg",
    "image/webp",
    "application/pdf",
    "application/octet-stream",
}

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_VISION_MODEL = os.getenv("LLM_VISION_MODEL", "gemini-2.5-flash")

RANDOM_SEED = 42


@dataclass(frozen=True)
class LimitSpec:
    food_type: str
    parameter: str
    limit: float
    unit: str
    citation: str
    is_official_fssai: bool
    baseline_mean: float
    baseline_log_sigma: float


def load_limit_specs() -> list[LimitSpec]:
    limits_path = DATA_DIR / "fssai_limits.json"
    with limits_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return [LimitSpec(**item) for item in raw["limits"]]


def get_limit_lookup() -> dict[tuple[str, str], LimitSpec]:
    return {(spec.food_type, spec.parameter): spec for spec in load_limit_specs()}
