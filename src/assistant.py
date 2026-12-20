"""Главная точка входа логики ассистента: функция answer().

Формат результата зафиксирован в docs/03_architecture.md («Контракт функции ответа», пп. 1-9).
По нему QA считает метрики, поэтому поля не меняем без согласования.

Путь вопроса:
1. Служебные случаи (пустое, слишком длинное, приветствие): ответ без поиска.
2. Поиск top-k по базе (src/retriever.py). retrieved заполняется всегда, даже при отказе.
3. Если лучший score ниже RELEVANCE_THRESHOLD: проверка темы и отказ без генерации ответа.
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

from src import feedback
from src import llm, retriever, staff
from src.config import settings
from src.query import factual_subject, housing_eligibility, staff_listing, subject
from src.messages import msg
from src.grounding import (
    grounded_hint, live_data_limit, missing_deadline, prefix_address, scholarship_amount, stipend_overview, stipend_query,
    explicit_fact, missing_procedure, qualify_background, unsupported_excerpt, valid_references,
)

_GREETING_RE = re.compile(
    r"^\s*(начать|старт|start|привет\w*|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|hi|hello)[\s!.)]*$",
    re.IGNORECASE,
)



# Для общего запроса без уточняющих признаков предлагаем направления справки.
# Если студент назвал предмет, уровень, подразделение или другую деталь, решает поиск.
_GENERAL_QUERY_WORDS = frozenset(
    "а мне пожалуйста скажите подскажите хочу нужна нужен нужно можно где как какой какая какое какие "
    "что сколько найти посмотреть смотреть глянуть узнать взять получить оформить есть покажите расскажите про о".split()
)
_CLARIFICATION_OPTIONS = (
    (r"портал(?:а|е)?",
     "что именно вас интересует: адрес образовательного портала, доступ к нему, электронная зачётная книжка и журнал или ЭБС Znanium"),
    (r"перевод(?:а|е)?",
     "какой перевод вы имеете в виду: с платного обучения на бюджет или на другую специальность внутри университета"),
    (r"расписани[еяю]", "вам нужно расписание занятий или экзаменов"),
    (r"(?:стипенди[яию]|стипух[аиу]|стип[ау])", "вас интересует академическая, социальная или повышенная стипендия"),
    (r"(?:социальн\w*\s+стипенди\w*|стипенди\w*\s+социальн\w*)",
     "вам нужен размер социальной стипендии для ВО или СПО, условия назначения или порядок подачи заявления"),
    (r"справк[аиу]", "вам нужна справка об обучении, о доходах или об оплате для ФНС"),
    (r"практик[аиу]", "вас интересует выбор места для практики, порядок оформления или документы"),
    (r"корпус(?:а|е|ов)?", "вам нужна схема корпусов, адрес подразделения или корпус по шифру аудитории"),
    (r"(?:общежити[еяю]|общаг[аиу])", "вам нужен адрес общежития, порядок заселения или стоимость проживания"),
)
_TRANSLATION_REQUEST_RE = re.compile(
    r"\b(?:переведи(?:те)?|перевести)\b.*\b(?:на\s+англ(?:ийский)?|на\s+другой\s+язык)\b",
    re.IGNORECASE,
)
_EDUCATION_LEVEL_RE = re.compile(
    r"\b(?:(?-i:ВО|СПО)|высш\w+\s+образовани\w*|средн\w+\s+профессиональн\w+\s+образовани\w*|"
    r"многопрофильн\w+\s+колледж\w*|бакалавриат\w*|специалитет\w*)\b",
    re.IGNORECASE,
)
_EDUCATION_FOLLOWUP_RE = re.compile(
    r"^(?:а\s+)?(?:(?:если\s+)?я\s+(?:учусь\s+)?)?(?:(?:в|для)\s+)?(?:студент\w*\s+)?"
    r"(?:(?P<college>спо|колледж\w*|многопрофильн\w*\s+колледж\w*|"
    r"средн\w+\s+профессиональн\w+\s+образовани\w*)|во|вузе?|бакалавриат\w*|специалитет\w*|"
    r"магистратур\w*|высш\w+\s+образовани\w*)[\s?.!]*$",
    re.IGNORECASE,
)


def _ambiguous_short_reply(question: str) -> str | None:
    words = re.findall(r"[a-zа-я0-9-]+", question.casefold().replace("ё", "е"))
    topic = " ".join(word for word in words if word not in _GENERAL_QUERY_WORDS)
    for pattern, options in _CLARIFICATION_OPTIONS:
        if re.fullmatch(pattern, topic):
            return f"Уточните, пожалуйста, {options}?"
    return None


def _resolve_education_followup(question: str, previous: str) -> str | None:
    """Если уточнён только уровень, сохранить предмет и тип вопроса."""
    followup = _EDUCATION_FOLLOWUP_RE.fullmatch(question)
    if not followup or len(_EDUCATION_LEVEL_RE.findall(previous)) != 1:
        return None
    return _EDUCATION_LEVEL_RE.sub("СПО" if followup["college"] else "ВО", previous)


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


_NAMED_SECTION = re.compile(
    r'\b(?:в разделе|на странице|в документе)\s+(?:«([^»]+)»|"([^"]+)"|“([^”]+)”)',
    re.IGNORECASE,
)


def _section_context(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Для явно названного источника читаем прошедшие порог части по порядку."""
    match = _NAMED_SECTION.search(question)
    if not match and chunks and chunks[0].get("doc_id") and staff_listing(question):
        # У списков начало и продолжение могут быть разными фрагментами.
        same = [c for c in chunks if c.get("doc_id") == chunks[0]["doc_id"]]
        if len(same) > 1 and any(re.search(r"(?i)списк\w* преподавател", c["text"]) for c in same):
            return sorted(same, key=lambda c: c["chunk_id"])
    if not match or re.search(r'[«“"]', _NAMED_SECTION.sub("", question, count=1)):
        return chunks
    title = next(value for value in match.groups() if value).strip().casefold()
    selected = [c for c in chunks if (c.get("title") or "").strip().casefold() == title]
    if not selected or selected[0] is not chunks[0]:
        return chunks
    doc = selected[0].get("doc_id")
    if not doc or any(c.get("doc_id") != doc for c in selected):
        return chunks
    # В базе последний компонент chunk_id — порядковый номер внутри документа.
    return sorted(selected, key=lambda c: c["chunk_id"].rsplit("-", 1)[-1].zfill(10))


def _rag(
    q: str,
    started: float,
    *,
    history: list[dict[str, str]] | None = None,
    search_query: str | None = None,
    education_followup: bool = False,
    avoid_answer: str | None = None,
    extra_k: int = 0,
) -> dict[str, Any]:
    # --- поиск ---
    retrieval_query = search_query or q
    top_k = settings.top_k + max(0, extra_k)
    try:
        index = retriever.get_index(settings)
        chunks = getattr(index, "chunks", [])
        if isinstance(index, retriever.Index):
            q = index.vocabulary.clean(q)
            retrieval_query = index.vocabulary.clean(retrieval_query)
            if search_query:
                search_query = retrieval_query
        q = factual_subject(q)
        direct = staff.lookup(q, chunks)
        topic = subject(q)
        if not direct and stipend_query(topic):
            direct = stipend_overview(topic, chunks)
            if direct and topic != q:
                text, evidence = direct
                direct = (text + "\nПраво на стипендию при вашей форме обучения нужно уточнить отдельно.", evidence)
            if not direct and re.search(r"\b(?:у меня|моя|мне)\b", q, re.I):
                direct = ("Я не вижу ваших начислений. Уточните вид стипендии и уровень обучения (ВО или СПО).", [])
        if direct:
            text, evidence = direct
            return _result(
                text, sources=[_source(c) for c in evidence],
                retrieved=[retriever.Hit(c, 1.0, i).as_retrieved() for i, c in enumerate(evidence, 1)],
                context_chunk_ids=[c["chunk_id"] for c in evidence], started=started,
            )
        hits = index.search(retrieval_query, top_k, settings)
        clarification = _ambiguous_short_reply(subject(retrieval_query))
        if clarification:
            retrieved = [h.as_retrieved() for h in hits]
            return _result(clarification, retrieved=retrieved, started=started)
    except retriever.RetrievalError as exc:
        return _result(msg("error"), error=f"RetrievalError: {exc}", started=started)
    # Не подставляем случайную карточку из векторного поиска вместо
    # отсутствующего в справочнике человека.
    person = re.fullmatch(r"(?i)(?:а )?кто так(?:ой|ая) ([а-яё-]+)[?!. ]*", q)
    if person and not any(re.search(rf"(?i)\b{re.escape(person[1])}\b", c["text"]) for c in chunks):
        return _result("В моей базе нет сведений об этом человеке. Если это сотрудник МГТУ, "
                       "уточните ФИО и кафедру.", refused=True, retrieved=[h.as_retrieved() for h in hits],
                       started=started)
    limit = live_data_limit(q) or live_data_limit(retrieval_query)
    if limit:
        return _result(limit, refused=True, retrieved=[h.as_retrieved() for h in hits], started=started)

    rewritten = None
    if hits and hits[0].score < settings.query_rewrite_below:
        # Не отбрасываем исходную выдачу, если дополнительный поиск не удался.
        candidate = _rewrite(retrieval_query)
        if candidate:
            try:
                again = index.search(candidate, top_k, settings)
            except retriever.RetrievalError:
                again = []
            if again and again[0].score > hits[0].score:
                hits, rewritten = again, candidate
    retrieved = [h.as_retrieved() for h in hits]

    # --- порог: отказ без генерации ответа ---
    context = [h for h in hits if h.score >= settings.relevance_threshold]
    limit = live_data_limit(q, [h.chunk for h in context])
    if not limit and search_query and search_query != q:
        limit = live_data_limit(search_query, [h.chunk for h in context])
    if limit:
        return _result(limit, refused=True, retrieved=retrieved, started=started)
    if not context:
        # Отказ без генерации ответа. Короткая проверка темы (несколько токенов) решает, какую реплику
        # показать: «нет данных» или «я про учёбу в МГТУ». Для метрик оба случая - refused=true.
        kind = "no_data" if llm.is_on_topic(retrieval_query, settings) else "off_topic"
        return _result(msg(kind), refused=True, retrieved=retrieved, started=started)
    context_chunks = _section_context(q, [h.chunk for h in context])
    context_ids = [c["chunk_id"] for c in context_chunks]

    if missing_procedure(q, context_chunks):
        return _result(msg("no_data"), refused=True, retrieved=retrieved,
                       context_chunk_ids=context_ids, started=started)
    extracted = prefix_address(q, context_chunks) or explicit_fact(q, context_chunks)
    if not extracted and education_followup:
        extracted = scholarship_amount(q, context_chunks)
    if extracted:
        text, chunk = extracted
        return _result(
            text, sources=[_source(chunk)], retrieved=retrieved,
            context_chunk_ids=[chunk["chunk_id"]], started=started,
        )

    # --- генерация ---
    try:
        messages = llm.build_messages(
            q, context_chunks, rewritten or search_query, history=history, avoid_answer=avoid_answer,
        )
        if topic != q:
            messages[-1]["content"] += (
                "\nОтдели общий вопрос от личной ситуации. Если есть общее правило, изложи его со ссылкой, "
                "сохрани ограничения и отдельно укажи, что нельзя подтвердить для этого студента."
            )
        if housing_eligibility(q):
            messages[-1]["content"] += (
                "\nОпиши, кому и на какой период предоставляют место. Не смешивай общее право на место "
                "с приоритетом заселения, льготами или тарифом. Сохрани условия для указанной категории."
            )
        raw = llm.chat(messages, settings, max_tokens=384)
        if _garbled(raw):
            # Qwen изредка смешивает алфавиты внутри слова («специaleducationalного»): одна повторная попытка
            # с нулевой температурой. Повторный дефект обрабатываем ниже.
            retry = llm.chat(messages, settings, temperature=0.0, max_tokens=384)
            if not _garbled(retry):
                raw = retry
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
    if not kind and missing_deadline(q, raw):
        return _result(msg("no_data"), refused=True, retrieved=retrieved,
                       context_chunk_ids=context_ids, started=started)
    if kind == "off_topic":
        return _result(msg("off_topic"), refused=True, retrieved=retrieved, context_chunk_ids=context_ids, started=started)
    if kind == "no_data":
        # Отказ по существу (п. 8 контракта): refused=true, sources пуст. Если модель нашла
        # связанные сведения («где посмотреть»), показываем их вместе со ссылкой прямо в тексте.
        text = msg("no_data")
        hint = llm.strip_citations(rest)
        if hint and not _garbled(hint) and valid_references(rest, context_chunks):
            evidence = [context_chunks[n - 1] for n in llm.cited_numbers(rest, len(context_chunks))]
            if grounded_hint(q, hint, evidence, context_chunks):
                links = [_source(c) for c in evidence]
                # Маркер скрыт от пользователя. Подсказка не должна выглядеть полным ответом.
                text = hint if llm.classify(hint) == "no_data" else f"{text}\n\n{hint}"
                lines = [f"• {s['title']} {s['url']}".rstrip() for s in _unique_by_url(links)]
                text += "\n\n" + msg("see_also") + "\n" + "\n".join(lines)
        return _result(text, refused=True, retrieved=retrieved, context_chunk_ids=context_ids, started=started)

    cited = llm.cited_numbers(raw, len(context_chunks))
    sources = [_source(context_chunks[n - 1]) for n in cited]
    text = llm.strip_citations(raw)
    if topic != q and "заочн" in q.casefold():
        text = qualify_background(text, [context_chunks[n - 1] for n in cited])
    if not cited and re.fullmatch(r"(?i)(?:уточните|подскажите|какую именно|какой именно)[^.!?0-9:]*[?]", text):
        return _result(text, retrieved=retrieved, context_chunk_ids=context_ids, started=started)
    if not cited or not valid_references(raw, context_chunks) or _looks_broken(text, context_chunks) or _garbled(raw):
        # Модель вернула заголовок источника или пустоту вместо ответа: показываем лучший фрагмент.
        # Без корректной ссылки показываем сам фрагмент, не приписывая ему слова модели.
        best = context_chunks[cited[0] - 1] if cited else context_chunks[0]
        if unsupported_excerpt(q, best["text"]):
            return _result(msg("no_data"), refused=True, retrieved=retrieved,
                           context_chunk_ids=context_ids, started=started)
        text, sources = f"{msg('found_in_kb')}\n\n{best['text'].strip()}", [_source(best)]
    return _result(text, sources=sources, retrieved=retrieved, context_chunk_ids=context_ids, started=started)


_MIXED_SCRIPT_RE = re.compile(r"[а-яё][a-z]{2,}|[a-z]{2,}[а-яё]", re.IGNORECASE)


def _garbled(text: str) -> bool:
    """Слово, где кириллица и латиница перемешаны (кроме ссылок): признак сбоя генерации."""
    return any(_MIXED_SCRIPT_RE.search(w) for w in text.split() if "://" not in w and "." not in w.strip(".,;:!?»)"))


def _answer_internal(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    search_query: str | None = None,
    resolved_question: str | None = None,
    avoid_answer: str | None = None,
    extra_k: int = 0,
    started: float | None = None,
) -> dict[str, Any]:
    if started is None:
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
            result = _rag(resolved_question or q, started, history=None if resolved_question else history,
                          search_query=search_query, education_followup=resolved_question is not None,
                          avoid_answer=avoid_answer, extra_k=extra_k)
    except Exception as exc:
        result = _result(msg("error"), error=f"{type(exc).__name__}: {exc}", started=started)
    if history:
        result["contextual"] = True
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
    return (feedback.question_key(q), settings.kb_version, retriever.current_kb_hash(), settings.llm_model)


def _answer_version() -> str:
    """Версия «база + модель»: закреплённый 👍 ответ действует, только пока она не сменилась."""
    return f"standalone-v10|{settings.kb_version}|{retriever.current_kb_hash()[:16]}|{settings.llm_model}"


def _cache_drop(q: str) -> None:
    with _cache_lock:
        _cache.pop(_cache_key(q), None)


def _cache_get(q: str) -> dict[str, Any] | None:
    key = _cache_key(q)
    with _cache_lock:
        item = _cache.get(key)
        if item and time.monotonic() - item[0] < CACHE_TTL_S:
            return dict(item[1])
        _cache.pop(key, None)
    return None


def _cache_put(q: str, result: dict[str, Any]) -> None:
    if result.get("error") or result.get("contextual") or not result.get("retrieved"):
        return
    with _cache_lock:
        _cache[_cache_key(q)] = (time.monotonic(), dict(result))
        while len(_cache) > CACHE_MAX:
            _cache.pop(next(iter(_cache)))


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


FEEDBACK_EXTRA_K = 3  # сколько фрагментов добавить, если прошлый ответ на вопрос не помог


def answer_dialogue(question: str, history: list[dict[str, str]]) -> dict[str, Any]:
    """Ответить с учётом предыдущих реплик и оценок 👍/👎, сохраняя формат результата."""
    q = (question or "").strip()
    if not q or len(q) > settings.max_question_chars or _GREETING_RE.match(q) or _TRANSLATION_REQUEST_RE.search(q):
        return _answer_internal(q)
    started = time.perf_counter()
    # Приветствие и повтор того же вопроса не требуют передачи истории.
    # Любая переданная модели история исключает общий кэш
    # даже при сбое resolve_followup или неизменном поисковом запросе.
    previous = [m.get("content", "") for m in history if m.get("role") == "user"]
    if history and (not previous or any(not _GREETING_RE.match(t) and t != q for t in previous)):
        if previous:
            resolved = _resolve_education_followup(q, previous[-1])
            if not resolved and stipend_query(previous[-1]):
                level = _EDUCATION_FOLLOWUP_RE.fullmatch(q)
                if level:
                    resolved = previous[-1] + (" СПО" if level["college"] else " ВО")
            if resolved:
                return _answer_internal(q, history=history, resolved_question=resolved, started=started)
        try:
            search_query = llm.resolve_followup(q, history, settings)
        except Exception:
            search_query = q
        return _answer_internal(q, history=history, search_query=search_query, started=started)

    store = feedback.get_store(settings.log_dir)
    stats = store.stats(q)
    if stats and stats.disliked:
        # Прошлый ответ не помог: не отдаём его повторно, а генерируем заново с запасом контекста.
        cached = _cache_get(q)
        if cached is not None and (cached.get("answer") or "") not in stats.bad_answers:
            return _served(q, cached, started, stats)
        avoid = stats.bad_answers[-1] if stats.bad_answers else None
        result = _answer_internal(q, started=started, avoid_answer=avoid, extra_k=FEEDBACK_EXTRA_K)
        result["feedback_retry"] = True
        _cache_put(q, result)
        return result
    if stats and stats.liked:
        approved = store.approved(q, _answer_version())
        if approved is not None:
            return _served(q, approved, started, stats)
    cached = _cache_get(q)
    if cached is not None:
        return _served(q, cached, started, stats)
    result = _answer_internal(q, started=started)
    _cache_put(q, result)
    if stats and stats.liked:
        result["helpful_votes"] = stats.up
    return result


def _served(q: str, result: dict[str, Any], started: float, stats: feedback.QuestionStats | None) -> dict[str, Any]:
    """Готовый ответ (кэш или закреплённый 👍): быстро, с отметкой в логе."""
    result = dict(result)
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)
    if stats and stats.liked:
        result["helpful_votes"] = stats.up
    result["cached"] = True
    _log(q, result)
    return result


def register_feedback(
    *,
    peer_id: int,
    rating: str,
    question: str | None,
    result: dict[str, Any] | None,
    answer_id: str | None = None,
) -> None:
    """Учесть оценку из ВК: 👎 сбрасывает ответ из кэша, 👍 закрепляет его для следующих вопросов."""
    reply = (result or {}).get("answer")
    stats = feedback.get_store(settings.log_dir).record(
        peer_id=peer_id, rating=rating, question=question, answer=reply, answer_id=answer_id,
        contextual=bool((result or {}).get("contextual")),
    )
    if not question or stats is None:
        return
    store = feedback.get_store(settings.log_dir)
    if stats.disliked:
        _cache_drop(question)
        store.revoke(question, _answer_version())
    elif stats.liked and result and not result.get("error") and result.get("retrieved"):
        store.approve(question, _answer_version(), result)


def warm_up() -> None:
    """Построить индекс заранее (при старте бота), чтобы первый пользователь не ждал."""
    retriever.get_index(settings)
    llm.warm_up(settings)
