"""Загрузка реплик бота из config/messages.yaml (тексты хранятся отдельно от кода)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from src.config import settings

# Запасные тексты: нужны, только если файл реплик повреждён или удалён,
# чтобы бот не падал и всё равно мог ответить пользователю.
_FALLBACK = {
    "greeting": "Здравствуйте! Я неофициальный помощник студентов МГТУ (учебный прототип).",
    "stub": "Я пока в разработке. Ваш вопрос: «{question}».",
    "no_data": "В моей базе нет сведений по этому вопросу.",
    "off_topic": "Я отвечаю только на вопросы об учёбе и жизни в МГТУ.",
    "unsupported_task": "Я отвечаю на вопросы об учёбе и студенческой жизни МГТУ, но не выполняю перевод текстов. По справке об обучении могу отдельно подсказать порядок получения.",
    "empty_message": "Сообщение пустое. Напишите вопрос текстом.",
    "non_text_message": "Я понимаю только текст.",
    "too_long": "Слишком длинный вопрос, сократите до {limit} символов.",
    "error": "Технические неполадки, попробуйте позже.",
    "llm_timeout_fallback": "Не успел ответить, вот подходящий фрагмент из базы:",
    "sources_header": "Источник:",
    "see_also": "Где посмотреть:",
    "help": "Я отвечаю на вопросы об учёбе в МГТУ по своей базе знаний. Напишите «сброс», чтобы начать новую тему.",
    "slow_down": "Я ещё отвечаю на ваши предыдущие вопросы, дождитесь ответа.",
    "helped_before": "👍 Этот ответ уже отметили полезным: {n}.",
    "topics": "О чём можно спросить. Выберите тему:",
    "topic_examples": "{topic}: например, спросите так (или напишите свой вопрос):",
    "voice_heard": "🎤 Услышал: «{text}»",
    "voice_not_recognized": "Не удалось разобрать голосовое сообщение. Напишите вопрос текстом, пожалуйста.",
    "reset": "Начинаем с чистого листа. Задавайте новый вопрос.",
    "feedback_thanks": "Спасибо за оценку!",
    "feedback_sorry": "Спасибо, передам команде.",
    "found_in_kb": "Вот что нашёл в базе:",
    "queued": "Вопрос принят, вы {position}-й в очереди.",
    "busy": "Сейчас много вопросов, напишите через пару минут.",
}


@lru_cache(maxsize=1)
def _load(path: Path) -> dict[str, str]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return dict(_FALLBACK)
    if not isinstance(data, dict):
        return dict(_FALLBACK)
    merged = dict(_FALLBACK)
    merged.update({k: str(v).strip() for k, v in data.items() if v is not None})
    return merged


def msg(key: str, **kwargs: object) -> str:
    """Вернуть реплику по ключу с подстановкой значений."""
    text = _load(settings.messages_file).get(key, _FALLBACK.get(key, key))
    try:
        return text.format(**kwargs)
    except (KeyError, IndexError, ValueError):
        return text
