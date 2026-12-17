"""Главная точка входа логики ассистента: функция answer().

Формат результата зафиксирован в docs/03_architecture.md («Контракт функции ответа», пп. 1-9).
По нему QA считает метрики, поэтому поля не меняем без согласования.

Путь вопроса:
1. Служебные случаи (пустое, слишком длинное, приветствие): ответ без поиска.
2. Поиск top-k по базе (src/retriever.py). retrieved заполняется всегда, даже при отказе.
3. Если лучший score ниже RELEVANCE_THRESHOLD: отказ no_data без запуска LLM.
4. Генерация по фрагментам с порогом (src/llm.py). Маркер модели -> отказ no_data / off_topic.
5. Сбой поиска или LLM: refused=false, error заполнен. Если поиск успел найти фрагменты,
   пользователь получает лучший из них с источником (режим «модель не успела»).
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any

from src import llm, retriever
from src.config import settings
from src.messages import msg

_GREETING_RE = re.compile(
    r"^\s*(начать|старт|start|привет\w*|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|hi|hello)[\s!.)]*$",
    re.IGNORECASE,
)



# Однословные общие запросы не дают достаточного намерения для ответа.
# Поиск перед этим всё равно выполняется, чтобы сохранить retrieval-метрики.
_AMBIGUOUS_SHORT_REPLIES = {
    "портал": (
        "Уточните, пожалуйста, что именно вас интересует: адрес образовательного портала, "
        "доступ к нему, электронная зачётная книжка и журнал или ЭБС Znanium?"
    ),
    "перевод": (
        "Уточните, пожалуйста, какой перевод вы имеете в виду: с платного обучения на бюджет "
        "или на другую специальность внутри университета?"
    ),
}
_TRANSLATION_REQUEST_RE = re.compile(
    r"\b(?:переведи(?:те)?|перевести)\b.*\b(?:на\s+англ(?:ийский)?|на\s+другой\s+язык)\b",
    re.IGNORECASE,
)


def _ambiguous_short_reply(question: str) -> str | None:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", question.lower())
    if len(words) != 1:
        return None
    return _AMBIGUOUS_SHORT_REPLIES.get(words[0])


def _source(chunk: dict[str, Any]) -> dict[str, str]:
    return {
        "title": str(chunk.get("title") or ""),
        "url": str(chunk.get("source_url") or ""),
        "chunk_id": str(chunk["chunk_id"]),
    }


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
        # п. 7 контракта: параметры прогона, чтобы он воспроизводился по одной строке лога
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold,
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


def _unique_by_url(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    seen, out = set(), []
    for s in sources:
        key = s["url"] or s["title"]
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _looks_broken(text: str, chunks: list[dict[str, Any]]) -> bool:
    norm = re.sub(r"[\W_]+", " ", text).strip().lower()
    titles = {re.sub(r"[\W_]+", " ", str(c.get("title") or "")).strip().lower() for c in chunks}
    return not norm or norm in titles


def _fallback_text(chunk: dict[str, Any]) -> str:
    """Лучший найденный фрагмент как ответ, если модель не смогла ответить."""
    return f"{msg('llm_timeout_fallback')}\n\n{chunk['text'].strip()}"


def _rewrite(q: str) -> str | None:
    """Переписанный вопрос или None (сбой переписывания не мешает ответу)."""
    try:
        text = llm.rewrite_query(q, settings)
    except llm.LLMError:
        return None
    return text if text and text.lower() != q.lower() else None


def _rag(
    q: str,
    started: float,
    *,
    history: list[dict[str, str]] | None = None,
    search_query: str | None = None,
) -> dict[str, Any]:
    # --- поиск ---
    retrieval_query = search_query or q
    try:
        index = retriever.get_index(settings)
        hits = index.search(retrieval_query, settings.top_k, settings)
        clarification = _ambiguous_short_reply(q)
        if clarification:
            retrieved = [h.as_retrieved() for h in hits]
            return _result(clarification, retrieved=retrieved, started=started)
        rewritten = None
        if hits and hits[0].score < settings.query_rewrite_below:
            # Разговорный вопрос: просим модель переписать его литературно и ищем ещё раз.
            rewritten = _rewrite(retrieval_query)
            if rewritten:
                again = index.search(rewritten, settings.top_k, settings)
                if again and again[0].score > hits[0].score:
                    hits = again
    except retriever.RetrievalError as exc:
        return _result(msg("error"), error=f"RetrievalError: {exc}", started=started)
    retrieved = [h.as_retrieved() for h in hits]

    # --- порог: отказ без запуска модели ---
    context = [h for h in hits if h.score >= settings.relevance_threshold]
    if not context:
        # Отказ без генерации ответа. Короткая проверка темы (несколько токенов) решает, какую реплику
        # показать: «нет данных» или «я про учёбу в МГТУ». Для метрик оба случая - refused=true.
        kind = "no_data" if llm.is_on_topic(retrieval_query, settings) else "off_topic"
        return _result(msg(kind), refused=True, retrieved=retrieved, started=started)
    context_chunks = [h.chunk for h in context]
    context_ids = [c["chunk_id"] for c in context_chunks]

    # --- генерация ---
    try:
        raw = llm.chat(llm.build_messages(q, context_chunks, rewritten, history=history), settings)
    except llm.LLMError as exc:
        best = context_chunks[0]
        return _result(
            _fallback_text(best),
            sources=[_source(best)],
            retrieved=retrieved,
            context_chunk_ids=context_ids,
            error=f"{type(exc).__name__}: {exc}",
            started=started,
        )

    kind, rest = llm.split_marker(raw)
    if kind == "off_topic":
        return _result(msg("off_topic"), refused=True, retrieved=retrieved, context_chunk_ids=context_ids, started=started)
    if kind == "no_data":
        # Отказ по существу (п. 8 контракта): refused=true, sources пуст. Если модель нашла
        # связанные сведения («где посмотреть»), показываем их вместе со ссылкой прямо в тексте.
        text = msg("no_data")
        hint = llm.strip_citations(rest)
        if hint:
            text = hint
            links = [_source(context_chunks[n - 1]) for n in llm.cited_numbers(rest, len(context_chunks))]
            if links:
                lines = [f"• {s['title']} {s['url']}".rstrip() for s in _unique_by_url(links)]
                text += "\n\n" + msg("see_also") + "\n" + "\n".join(lines)
        return _result(text, refused=True, retrieved=retrieved, context_chunk_ids=context_ids, started=started)

    cited = llm.cited_numbers(raw, len(context_chunks)) or [1]
    sources = [_source(context_chunks[n - 1]) for n in cited]
    text = llm.strip_citations(raw)
    if _looks_broken(text, context_chunks):
        # Модель вернула заголовок источника или пустоту вместо ответа: показываем лучший фрагмент.
        best = context_chunks[cited[0] - 1]
        text, sources = f"{msg('found_in_kb')}\n\n{best['text'].strip()}", [_source(best)]
    return _result(text, sources=sources, retrieved=retrieved, context_chunk_ids=context_ids, started=started)


def _answer_internal(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    search_query: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    q = (question or "").strip()
    try:
        if not q:
            result = _result(msg("empty_message"), started=started)
        elif len(q) > settings.max_question_chars:
            result = _result(msg("too_long", limit=settings.max_question_chars), started=started)
        elif _GREETING_RE.match(q):
            result = _result(msg("greeting"), started=started)
        elif _TRANSLATION_REQUEST_RE.search(q):
            result = _result(msg("unsupported_task"), refused=True, started=started)
        else:
            result = _rag(q, started, history=history, search_query=search_query)
    except Exception as exc:
        result = _result(msg("error"), error=f"{type(exc).__name__}: {exc}", started=started)
    _log(q, result)
    return result


def answer(question: str) -> dict[str, Any]:
    """Ответить на отдельный вопрос; публичный контракт benchmark не меняется."""
    return _answer_internal(question)


# Кэш ответов на самостоятельные вопросы (кнопки частых вопросов, повторы): ответ за доли секунды
# вместо 10-30 с генерации на CPU. Только для бота: answer() (benchmark) кэш не использует,
# иначе исказились бы latency_ms. Ключ включает версию базы и модель, поэтому смена базы
# или модели сбрасывает кэш сама. Ошибки и ответы-фолбэки не кэшируются.
CACHE_TTL_S = 60 * 60
CACHE_MAX = 500
_cache: dict[tuple[str, str, str, str], tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def _cache_key(q: str) -> tuple[str, str, str, str]:
    norm = " ".join(re.findall(r"[a-zа-яё0-9]+", q.lower().replace("ё", "е")))
    return (norm, settings.kb_version, retriever.current_kb_hash(), settings.llm_model)


def _cache_get(q: str) -> dict[str, Any] | None:
    key = _cache_key(q)
    with _cache_lock:
        item = _cache.get(key)
        if item and time.monotonic() - item[0] < CACHE_TTL_S:
            return dict(item[1])
        _cache.pop(key, None)
    return None


def _cache_put(q: str, result: dict[str, Any]) -> None:
    if result.get("error") or not result.get("retrieved"):
        return
    with _cache_lock:
        _cache[_cache_key(q)] = (time.monotonic(), dict(result))
        while len(_cache) > CACHE_MAX:
            _cache.pop(next(iter(_cache)))


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def answer_dialogue(question: str, history: list[dict[str, str]]) -> dict[str, Any]:
    """Ответить с учётом предыдущих реплик, сохраняя прежний формат результата."""
    q = (question or "").strip()
    if not q or _GREETING_RE.match(q) or _TRANSLATION_REQUEST_RE.search(q):
        return _answer_internal(q)
    search_query = q
    if history:
        try:
            search_query = llm.resolve_followup(q, history, settings)
        except Exception:
            search_query = q
    standalone = search_query == q  # вопрос понятен без истории -> ответ можно переиспользовать
    if standalone:
        started = time.perf_counter()
        cached = _cache_get(q)
        if cached is not None:
            cached["latency_ms"] = int((time.perf_counter() - started) * 1000)
            _log(q, {**cached, "cached": True})
            return cached
    result = _answer_internal(q, history=history or None, search_query=None if standalone else search_query)
    if standalone:
        _cache_put(q, result)
    return result


def warm_up() -> None:
    """Построить индекс заранее (при старте бота), чтобы первый пользователь не ждал."""
    retriever.get_index(settings)
    llm.warm_up(settings)
