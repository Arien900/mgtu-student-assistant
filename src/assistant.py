"""Главная точка входа логики ассистента: функция answer().

Формат результата зафиксирован в docs/03_architecture.md («Контракт функции ответа»).
По нему QA (Лера) считает метрики, поэтому поля НЕ меняем без согласования.

Сейчас (этап каркаса, до 7 декабря) answer() — заглушка: поиск по базе и LLM ещё
не подключены. Структура ответа уже полностью соответствует контракту, чтобы
скрипт прогона benchmark можно было писать параллельно.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

from src.config import settings
from src.messages import msg

_GREETING_RE = re.compile(
    r"^\s*(начать|старт|start|привет\w*|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|hi|hello)[\s!.)]*$",
    re.IGNORECASE,
)


def _result(
    text: str,
    *,
    refused: bool = False,
    sources: list[dict[str, str]] | None = None,
    retrieved: list[dict[str, Any]] | None = None,
    context_chunk_ids: list[str] | None = None,
    error: str | None = None,
    started: float,
) -> dict[str, Any]:
    """Собрать ответ строго по контракту из docs/03_architecture.md."""
    return {
        "answer": text,
        "refused": refused,
        "sources": sources or [],
        "retrieved": retrieved or [],
        "context_chunk_ids": context_chunk_ids or [],
        "error": error,
        "kb_version": settings.kb_version,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


def _log(question: str, result: dict[str, Any]) -> None:
    """Сохранить запрос и результат в logs/answers.jsonl (нужно для метрик, FR-8).

    Ошибка записи лога не должна ломать ответ пользователю.
    """
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "question": question, **result}
        with (settings.log_dir / "answers.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def answer(question: str) -> dict[str, Any]:
    """Ответить на вопрос пользователя. Возвращает dict по контракту."""
    started = time.perf_counter()
    q = (question or "").strip()

    try:
        if not q:
            result = _result(msg("empty_message"), started=started)
        elif len(q) > settings.max_question_chars:
            result = _result(msg("too_long", limit=settings.max_question_chars), started=started)
        elif _GREETING_RE.match(q):
            result = _result(msg("greeting"), started=started)
        else:
            # TODO (до 11 декабря): поиск фрагментов -> проверка порога -> LLM -> источники.
            result = _result(msg("stub", question=q[:200]), started=started)
    except Exception as exc:  # бот не должен падать из-за одного вопроса
        result = _result(msg("error"), error=f"{type(exc).__name__}: {exc}", started=started)

    _log(q, result)
    return result
