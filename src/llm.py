"""Генерация ответа локальной LLM через Ollama /api/chat (только CPU).

Модель отвечает строго по переданным фрагментам. Если ответа во фрагментах нет, она
возвращает маркер NO_DATA_MARKER, если вопрос не про учёбу и жизнь в МГТУ - OFF_TOPIC_MARKER.
Флаг refused по этим маркерам ставит код answer(), а не разбор свободного текста.
"""
from __future__ import annotations

import re
from typing import Any

import requests

from src.config import Settings, settings

NO_DATA_MARKER = "НЕТ_ДАННЫХ"
OFF_TOPIC_MARKER = "ВНЕ_ТЕМЫ"
# Сколько Ollama держит модель в памяти после запроса. По умолчанию 5 минут, после чего первый
# вопрос ждёт загрузки модели (на слабом ПК до минуты). Бот держит её загруженной.
KEEP_ALIVE = "24h"

SYSTEM_PROMPT = f"""Ты Магни, неофициальный помощник студентов МГТУ им. Г. И. Носова (учебный прототип, не сервис университета).
Отвечаешь на вопросы студентов только по ФРАГМЕНТАМ из базы знаний, которые даны ниже.

Правила:
1. Используй только факты из фрагментов. Ничего не добавляй от себя: ни чисел, ни дат, ни адресов, ни имён, ни ссылок, которых нет во фрагментах.
2. После каждого факта ставь номер фрагмента в квадратных скобках, например [1] или [2][3].
3. Если вопрос не касается учёбы, университета или студенческой жизни, ответь ровно одним словом: {OFF_TOPIC_MARKER}
4. Если во фрагментах нет ответа и нет ничего полезного по теме вопроса, ответь ровно одним словом: {NO_DATA_MARKER}
5. Если точного ответа нет, но во фрагментах есть полезные связанные сведения (где посмотреть, куда обратиться),
   первой строкой напиши {NO_DATA_MARKER}, а со следующей строки одним предложением скажи, каких сведений нет,
   и дай эти связанные сведения со ссылками [n].
6. Если фрагменты противоречат друг другу, назови оба варианта со ссылками и скажи, что сведения расходятся.
7. Если вопрос неоднозначный (например, не указан институт или корпус), назови подходящие варианты из фрагментов или попроси уточнить.
8. Вопрос может быть написан разговорно или со сленгом («препод», «общага», «стипуха», «пары»): пойми его смысл.

Стиль: по-русски, на «вы», вежливо и тепло, коротко (1-4 предложения), без канцелярита и без эмодзи.
Не пиши «согласно фрагменту» и не пересказывай правила."""

REWRITE_PROMPT = (
    "Перепиши вопрос студента МГТУ им. Носова (Магнитогорск) понятным литературным русским языком: "
    "раскрой сленг, сокращения и опечатки (препод - преподаватель, уник/универ - университет, "
    "общага - общежитие, стипуха - стипендия, пары - занятия, хвосты - академические задолженности, "
    "физра - физкультура, сем - семестр). Не отвечай на вопрос и ничего не добавляй. "
    "Выведи только переписанный вопрос одной строкой."
)

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


class LLMError(RuntimeError):
    """Модель недоступна, не успела ответить или вернула пустой ответ."""


class LLMTimeout(LLMError):
    pass


def build_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for n, chunk in enumerate(chunks, 1):
        meta = chunk.get("title") or ""
        if chunk.get("updated_date"):
            meta += f" (обновлено {chunk['updated_date']})"
        parts.append(f"[{n}] {meta}\n{chunk['text']}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict[str, Any]], rewritten: str | None = None) -> list[dict[str, str]]:
    user = f"ФРАГМЕНТЫ:\n{build_context(chunks)}\n\nВОПРОС: {question}"
    if rewritten and rewritten.lower() != question.lower():
        user += f"\n(то есть: {rewritten})"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def rewrite_query(question: str, cfg: Settings = settings) -> str:
    """Переписать разговорный вопрос литературно, чтобы поиск нашёл нужный фрагмент."""
    messages = [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}]
    text = chat(messages, cfg, temperature=0.0, max_tokens=60)
    return text.strip().strip("«»\"'").splitlines()[0].strip()


def chat(
    messages: list[dict[str, str]],
    cfg: Settings = settings,
    *,
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> str:
    """Отправить диалог модели и вернуть текст ответа."""
    options: dict[str, Any] = {"num_gpu": 0, "temperature": temperature, "num_ctx": cfg.llm_num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    if cfg.llm_num_threads > 0:
        options["num_thread"] = cfg.llm_num_threads
    payload: dict[str, Any] = {
        "model": cfg.llm_model,
        "messages": messages,
        "stream": False,
        "options": options,
        "keep_alive": KEEP_ALIVE,
    }
    if cfg.llm_model.lower().startswith("qwen3"):
        payload["think"] = False  # режим рассуждений у Qwen3 сильно замедляет ответ на CPU
    try:
        resp = requests.post(f"{cfg.ollama_url}/api/chat", json=payload, timeout=cfg.llm_timeout_s)
    except requests.Timeout as exc:
        raise LLMTimeout(f"модель {cfg.llm_model} не ответила за {cfg.llm_timeout_s} с") from exc
    except requests.RequestException as exc:
        raise LLMError(f"Ollama недоступна ({cfg.ollama_url}): {exc}") from exc
    if resp.status_code == 404:
        raise LLMError(f"модель {cfg.llm_model} не найдена: выполните `ollama pull {cfg.llm_model}`")
    if resp.status_code != 200:
        raise LLMError(f"Ollama /api/chat вернула {resp.status_code}: {resp.text[:200]}")
    try:
        text = (resp.json().get("message") or {}).get("content") or ""
    except ValueError as exc:
        raise LLMError("Ollama вернула не JSON") from exc
    text = text.strip()
    if not text:
        raise LLMError("модель вернула пустой ответ")
    return text


def split_marker(text: str) -> tuple[str | None, str]:
    """Разделить ответ модели на маркер ('no_data' / 'off_topic' / None) и остальной текст.

    Маркер засчитывается, только если ответ им начинается: фраза с «НЕТ_ДАННЫХ» в середине
    ответа отказом не считается. Текст после маркера - частичный ответ с подсказкой, где искать.
    """
    kind = classify(text)
    if kind is None:
        return None, text
    marker = OFF_TOPIC_MARKER if kind == "off_topic" else NO_DATA_MARKER
    rest = text.strip().lstrip("«»\"'*").strip()
    rest = rest[len(marker):] if rest.upper().startswith(marker) else rest.split("\n", 1)[-1]
    rest = rest.lstrip(" .:!-—\n«»\"'*").strip()
    return kind, rest


def warm_up(cfg: Settings = settings) -> None:
    """Загрузить модель в память заранее (пустой запрос без генерации)."""
    try:
        requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={"model": cfg.llm_model, "keep_alive": KEEP_ALIVE, "options": {"num_gpu": 0}},
            timeout=max(cfg.llm_timeout_s, 120),
        )
    except requests.RequestException:
        pass  # прогрев необязателен: при первом вопросе модель загрузится сама


def classify(text: str) -> str | None:
    """Вернуть 'no_data' / 'off_topic', если модель ответила маркером, иначе None.

    Маркер засчитывается, только если ответ им начинается или из него и состоит:
    фраза вида «по стипендии НЕТ_ДАННЫХ о сроках» в середине ответа отказом не считается.
    """
    head = text.strip().strip("«»\"'.!*").upper()
    if head.startswith(OFF_TOPIC_MARKER):
        return "off_topic"
    if head.startswith(NO_DATA_MARKER) or head.replace(" ", "_").startswith(NO_DATA_MARKER):
        return "no_data"
    return None


def cited_numbers(text: str, n_chunks: int) -> list[int]:
    """Номера фрагментов [n], на которые сослалась модель, в порядке первого упоминания."""
    seen: list[int] = []
    for m in _CITATION_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_chunks and n not in seen:
            seen.append(n)
    return seen


def strip_citations(text: str) -> str:
    """Убрать [n] из текста для пользователя (источники бот показывает отдельным списком)."""
    text = _CITATION_RE.sub("", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.replace(NO_DATA_MARKER, "").replace(OFF_TOPIC_MARKER, "").strip()
