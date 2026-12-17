"""Настройки проекта. Все значения берутся из файла .env (шаблон: .env.example).

Секреты (токен ВК) хранятся только в .env, который не попадает в Git.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная {name} в .env должна быть целым числом, сейчас: {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw.replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"Переменная {name} в .env должна быть числом, сейчас: {raw!r}") from exc


def _ids(name: str) -> frozenset[int]:
    raw = os.getenv(name, "")
    try:
        return frozenset(int(x) for x in raw.replace(";", ",").split(",") if x.strip())
    except ValueError as exc:
        raise ValueError(f"{name} в .env: числа через запятую (VK id), сейчас: {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    # ВКонтакте
    vk_group_token: str
    vk_group_id: int
    vk_api_version: str

    # RAG
    top_k: int
    max_chunks_per_doc: int
    relevance_threshold: float
    query_rewrite_below: float  # ниже этого score вопрос переписывается моделью и ищется ещё раз
    kb_version: str

    # Модели (локально через Ollama, только CPU)
    ollama_url: str
    embedding_model: str
    llm_model: str
    llm_timeout_s: int
    llm_num_ctx: int
    llm_num_threads: int  # 0 = Ollama выбирает сам

    # Прочее
    messages_file: Path
    log_dir: Path
    max_question_chars: int
    admin_ids: frozenset[int] = frozenset()  # VK id администраторов: им доступна команда /stats


def load_settings() -> Settings:
    return Settings(
        vk_group_token=os.getenv("VK_GROUP_TOKEN", "").strip(),
        vk_group_id=_int("VK_GROUP_ID", 0),
        vk_api_version=os.getenv("VK_API_VERSION", "5.199").strip() or "5.199",
        top_k=_int("TOP_K", 5),
        max_chunks_per_doc=_int("MAX_CHUNKS_PER_DOC", 2),
        relevance_threshold=_float("RELEVANCE_THRESHOLD", 0.48),
        query_rewrite_below=_float("QUERY_REWRITE_BELOW", 0.55),
        kb_version=os.getenv("KB_VERSION", "v0.2").strip() or "v0.2",
        ollama_url=(os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").strip() or "http://127.0.0.1:11434").rstrip("/"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3").strip() or "bge-m3",
        llm_model=os.getenv("LLM_MODEL", "qwen2.5:7b").strip() or "qwen2.5:7b",
        llm_timeout_s=_int("LLM_TIMEOUT_S", 60),
        llm_num_ctx=_int("LLM_NUM_CTX", 4096),
        llm_num_threads=_int("LLM_NUM_THREADS", 0),
        messages_file=ROOT_DIR / (os.getenv("MESSAGES_FILE", "config/messages.yaml").strip() or "config/messages.yaml"),
        log_dir=ROOT_DIR / (os.getenv("LOG_DIR", "logs").strip() or "logs"),
        max_question_chars=_int("MAX_QUESTION_CHARS", 1000),
        admin_ids=_ids("ADMIN_IDS"),
    )


settings = load_settings()
