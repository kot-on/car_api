"""Настройки сервиса: всё берётся из переменных окружения (и из .env, если он есть)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

# .env читается один раз при старте; уже заданные переменные окружения приоритетнее
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env", override=False)
except ModuleNotFoundError:  # python-dotenv не установлен — работаем только на env
    pass

API_VERSION = "1.2.0"

# --- модель ---
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR.parent / "resnet18-finetuned-v2.pt"))
)
_cn = os.getenv("CLASS_NAMES_PATH")
CLASS_NAMES_PATH = Path(_cn) if _cn else None

# --- сервер ---
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# --- лимиты ---
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "3"))

# --- авторизация ---
API_USER = os.getenv("API_USER", "student")
API_PASSWORD = os.getenv("API_PASSWORD", "changeme")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MIN = int(os.getenv("JWT_EXPIRE_MIN", "30"))

JWT_SECRET_FROM_ENV = bool(os.getenv("JWT_SECRET"))
JWT_SECRET = os.getenv("JWT_SECRET") or secrets.token_urlsafe(32)
