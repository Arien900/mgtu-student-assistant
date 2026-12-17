"""Общие настройки тестов: без интернета, без Ollama, без реального logs/."""
from __future__ import annotations

import dataclasses
import json
import math
from typing import Any, Callable

import pytest

import src.assistant
from src import llm, retriever

# Маленькая тестовая база (синтетика, не факты о МГТУ).
FAKE_CHUNKS = [
    {"chunk_id": "docs-t-01", "doc_id": "docs-t", "title": "Справки", "source_url": "https://example.test/docs",
     "text": "Справку об обучении заказывают в личном кабинете, готовится три дня.", "updated_date": ""},
    {"chunk_id": "docs-t-02", "doc_id": "docs-t", "title": "Справки", "source_url": "https://example.test/docs",
     "text": "Справку о доходах выдаёт бухгалтерия.", "updated_date": ""},
    {"chunk_id": "stip-t-01", "doc_id": "stip-t", "title": "Стипендии", "source_url": "https://example.test/stip",
     "text": "Академическую стипендию платят по итогам сессии без троек.", "updated_date": "2026-09-21"},
    {"chunk_id": "staff-t-01", "doc_id": "staff-t", "title": "Педагогический состав",
     "source_url": "https://example.test/staff",
     "text": "Списки преподавателей опубликованы по кафедрам в разделе «Педагогический состав».", "updated_date": ""},
]

# Детерминированные «эмбеддинги»: по одному измерению на ключевое слово + постоянное смещение.
# Запрос с тем же ключевым словом получает высокий score (~0.96), без ключевых слов - низкий (~0.29).
KEYWORDS = ["справк", "доход", "стипенд", "преподават"]


def fake_vector(text: str) -> list[float]:
    low = text.lower()
    v = [1.0 if kw in low else 0.0 for kw in KEYWORDS] + [0.3]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


class FakeOllama:
    """Подмена Ollama: считает вызовы, ответ модели задаётся в тесте."""

    def __init__(self) -> None:
        self.embed_calls = 0
        self.chat_calls: list[list[dict[str, str]]] = []
        self.reply: str | Exception | Callable[[list[dict[str, str]]], str] = "Справку заказывают в личном кабинете [1]."
        self.rewrite_reply: str | Exception | None = None  # None = вернуть вопрос как есть
        self.topic_reply: str | Exception = "ДА"  # проверка «вопрос про учёбу?» при отказе по порогу

    def embed(self, texts: list[str], cfg: Any = None, timeout: float = 0) -> list[list[float]]:
        self.embed_calls += 1
        return [fake_vector(t) for t in texts]

    def chat(self, messages, cfg=None, *, temperature=0.1, max_tokens=None) -> str:
        self.chat_calls.append(messages)
        if messages[0]["content"] == llm.TOPIC_PROMPT:
            if isinstance(self.topic_reply, Exception):
                raise self.topic_reply
            return self.topic_reply
        is_rewrite = messages[0]["content"] == llm.REWRITE_PROMPT
        reply = self.rewrite_reply if is_rewrite else self.reply
        if is_rewrite and reply is None:
            return messages[-1]["content"]
        if isinstance(reply, Exception):
            raise reply
        return reply(messages) if callable(reply) else reply

    @property
    def answer_calls(self) -> list[list[dict[str, str]]]:
        return [m for m in self.chat_calls if m[0]["content"] not in (llm.REWRITE_PROMPT, llm.TOPIC_PROMPT)]


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Лог во временный каталог, параметры RAG фиксированы (не зависят от локального .env)."""
    patched = dataclasses.replace(
        src.assistant.settings,
        log_dir=tmp_path / "logs",
        top_k=3,
        relevance_threshold=0.48,
        query_rewrite_below=0.55,
        kb_version="v-test",
    )
    monkeypatch.setattr(src.assistant, "settings", patched)
    return patched


@pytest.fixture
def isolated_log_dir(isolated_settings):
    return isolated_settings.log_dir


@pytest.fixture(autouse=True)
def fake_ollama(tmp_path, monkeypatch) -> FakeOllama:
    """Все тесты работают с тестовой базой и подменённой Ollama."""
    fake = FakeOllama()
    chunks_file = tmp_path / "chunks.jsonl"
    chunks_file.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in FAKE_CHUNKS) + "\n", encoding="utf-8")
    monkeypatch.setattr(retriever, "CHUNKS_FILE", chunks_file)
    monkeypatch.setattr(retriever, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(retriever, "_index", None)
    monkeypatch.setattr(retriever, "embed", fake.embed)
    monkeypatch.setattr(llm, "chat", fake.chat)
    return fake


@pytest.fixture(autouse=True)
def clear_answer_cache():
    """Кэш ответов бота общий на процесс: каждый тест начинает с пустого."""
    from src import assistant, feedback

    assistant.clear_cache()
    feedback.reset_store()
    yield
    assistant.clear_cache()
    feedback.reset_store()
