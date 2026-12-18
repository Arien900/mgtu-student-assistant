"""VK-бот сообщества на Bots Long Poll API.

Long Poll не требует белого IP и открытых портов: бот сам опрашивает сервер ВК.
Запуск из корня репозитория:

    python -m src.vk_bot

Остановка: Ctrl+C. Настройка сообщества и токена: docs/vk_setup.md.
"""
from __future__ import annotations

import json
import logging
import random
import re
import uuid
from datetime import datetime, timezone
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import requests

from src import feedback
from src.assistant import _GREETING_RE, answer, answer_dialogue, register_feedback, warm_up
from src.config import Settings, settings
from src.dialogue import DialogueMemory
from src.messages import msg

API_URL = "https://api.vk.com/method/"
VK_MESSAGE_LIMIT = 4096  # максимальная длина одного сообщения ВК
SAFE_CHUNK = 4000        # режем с запасом
LONGPOLL_WAIT = 25       # секунд ожидания событий на сервере ВК
TYPING_INTERVAL = 5      # как часто продлевать «печатает», пока модель думает
MAX_PER_PEER = 3  # больше вопросов в очереди от одного человека не принимаем (флуд)
MAX_QUEUE = 20           # больше вопросов в очереди не берём, просим написать позже
# Временные ошибки VK API: ждём и повторяем (1 неизвестная, 6 слишком много запросов,
# 9 флуд-контроль, 10 внутренняя ошибка сервера ВК)
RETRYABLE_VK_ERRORS = {1, 6, 9, 10}

# Команды, которые бот обрабатывает сам, без поиска по базе.
RESET_RE = re.compile(
    r"^\s*/?(сброс|сбросить(\s+диалог)?|reset|новая\s+тема|начать\s+заново|забудь(\s+вс[её])?)\s*[.!]*\s*$",
    re.IGNORECASE,
)
HELP_RE = re.compile(
    r"^\s*/?(помощь|help|меню|команды|что\s+ты\s+умеешь|что\s+умеешь|как\s+пользоваться)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
TOPICS_RE = re.compile(
    r"^\s*/?(📚\s*)?(темы|тема|каталог|что\s+ты\s+знаешь|о\s+ч[её]м\s+(можно\s+)?(спросить|спрашивать)|"
    r"какие\s+(есть\s+)?темы|разделы)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
STATS_RE = re.compile(r"^\s*/(stats|статистика)\s*$", re.IGNORECASE)

# Темы базы знаний и примеры вопросов (подпись кнопки = текст вопроса, не длиннее 40 символов).
# Все примеры проверены: ответ есть в базе (data/raw).
TOPICS: dict[str, tuple[str, list[str]]] = {
    "study": ("📘 Учёба", ["Как пересдать экзамен?", "Что такое индивидуальный учебный план?",
                          "Как оформить академический отпуск?"]),
    "schedule": ("🗓 Расписание", ["Где посмотреть расписание занятий?", "Во сколько начинается первая пара?",
                                  "Где расписание экзаменов?"]),
    "documents": ("📄 Справки", ["Как заказать справку об обучении?", "Как получить справку для вычета?",
                                "Как получить диплом?"]),
    "stipend": ("💰 Стипендии", ["Какие есть стипендии?", "Когда выплачивают стипендию?",
                               "Кто получает социальную стипендию?"]),
    "campus": ("🏠 Общежития", ["Как заселиться в общежитие?", "Как оплатить общежитие?",
                              "Где схема корпусов?"]),
    "structure": ("🏛 Структура", ["Какие институты есть в МГТУ?", "Кто ректор МГТУ?",
                                  "Где дирекция ИЭиАС?"]),
    "navigation": ("🧭 Аудитории", ["Как понять номер аудитории 2-305?", "Как оформить пропуск?",
                                   "Что значит буква «к» в аудитории?"]),
    "career": ("💼 Практика", ["Где смотреть вакансии и стажировки?", "Чем помогает Центр карьеры?",
                              "Как проходит практика?"]),
    "life": ("🎉 Студжизнь", ["Какие есть студенческие объединения?", "Есть ли в МГТУ психолог?",
                             "Где поплавать в бассейне?"]),
    "services": ("🛠 Сервисы", ["Как восстановить доступ к порталу?", "Какие есть электронные библиотеки?",
                               "Как встать на воинский учёт?"]),
}


def topics_keyboard() -> str:
    """Инлайн-меню тем (2 кнопки в ряд, 10 тем - лимит ВК на инлайн-клавиатуру)."""
    items = [_button(title, "primary", {"topic": key}) for key, (title, _) in TOPICS.items()]
    return json.dumps({"inline": True, "buttons": [items[i:i + 2] for i in range(0, len(items), 2)]},
                      ensure_ascii=False)


def topic_questions_keyboard(key: str) -> str:
    """Примеры вопросов темы: нажатие отправляет текст кнопки боту как обычный вопрос."""
    rows = [[_button(q)] for q in TOPICS[key][1]]
    rows.append([_button("📚 Темы")])
    return json.dumps({"inline": True, "buttons": rows}, ensure_ascii=False)


def voice_transcript(message: dict[str, Any]) -> str | None:
    """Текст голосового сообщения, если ВК уже его расшифровал (поле transcript)."""
    for att in message.get("attachments") or []:
        audio = att.get("audio_message") if isinstance(att, dict) else None
        if isinstance(audio, dict) and str(audio.get("transcript") or "").strip():
            return str(audio["transcript"]).strip()
    return None


def has_voice(message: dict[str, Any]) -> bool:
    return any(isinstance(a, dict) and a.get("type") == "audio_message" for a in message.get("attachments") or [])


# Ошибки VK API, когда клавиатура недоступна (отключены возможности ботов, старый клиент).
KEYBOARD_ERRORS = {911, 912, 913}


def _button(label: str, color: str = "secondary", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    action: dict[str, Any] = {"type": "text", "label": label}
    if payload:
        action["payload"] = json.dumps(payload, ensure_ascii=False)
    return {"action": action, "color": color}


# Постоянная клавиатура: частые вопросы одним нажатием (текст кнопки уходит боту как вопрос).
MAIN_KEYBOARD = json.dumps(
    {
        "one_time": False,
        "buttons": [
            [_button("Как получить справку?", "primary"), _button("Какие есть стипендии?", "primary")],
            [_button("Где расписание занятий?", "primary"), _button("Где схема корпусов?", "primary")],
            [_button("📚 Темы", "positive"), _button("Помощь"), _button("Сбросить диалог")],
        ],
    },
    ensure_ascii=False,
)


def feedback_keyboard(answer_id: str, source_url: str | None = None) -> str:
    """Кнопки оценки под ответом (и ссылка на источник, если она есть)."""
    rows: list[list[dict[str, Any]]] = [[
        _button("👍 Помогло", "positive", {"fb": "up", "id": answer_id}),
        _button("👎 Не помогло", "negative", {"fb": "down", "id": answer_id}),
    ]]
    if source_url and source_url.startswith(("http://", "https://")):
        rows.append([{"action": {"type": "open_link", "link": source_url, "label": "📄 Открыть источник"}}])
    return json.dumps({"inline": True, "buttons": rows}, ensure_ascii=False)


def parse_payload(message: dict[str, Any]) -> dict[str, Any]:
    raw = message.get("payload")
    if not raw:
        return {}
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


log = logging.getLogger("vk_bot")


class VkApiError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"VK API error {code}: {message}")
        self.code = code
        self.message = message


# Понятные подсказки для частых ошибок настройки (коды из документации VK API)
_HINTS = {
    5: "Неверный или отозванный токен. Создайте новый ключ доступа сообщества (docs/vk_setup.md, шаг 3).",
    15: "Нет доступа. Проверьте права ключа: нужны «сообщения сообщества» и «управление сообществом».",
    27: "Используется ключ пользователя вместо ключа сообщества.",
    100: "Неверный параметр. Проверьте VK_GROUP_ID (число без минуса и без 'club').",
    901: "Пользователь не разрешил сообщения от сообщества (он должен сначала написать сам).",
}


def split_message(text: str, limit: int = SAFE_CHUNK) -> list[str]:
    """Разбить длинный ответ на части не длиннее limit, по возможности по абзацам/строкам."""
    text = text.strip()
    if not text:
        return []
    parts: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def format_reply(result: dict[str, Any]) -> str:
    """Превратить результат answer() в текст сообщения: ответ + источники."""
    text = (result.get("answer") or "").strip() or msg("error")
    sources = result.get("sources") or []
    if sources:
        lines: list[str] = []
        seen: set[str] = set()
        for s in sources:
            title = (s.get("title") or "").strip()
            url = (s.get("url") or "").strip()
            key = url or title
            if not key or key in seen:  # несколько фрагментов одного документа - одна ссылка
                continue
            seen.add(key)
            lines.append(f"• {title} {url}".strip() if title else f"• {url}")
            if len(lines) == 3:
                break
        if lines:
            text += "\n\n" + msg("sources_header") + "\n" + "\n".join(lines)
    votes = result.get("helpful_votes")
    if isinstance(votes, int) and votes > 0 and not result.get("refused"):
        text += "\n\n" + msg("helped_before", n=votes)
    return text


class VkBot:
    def __init__(
        self,
        cfg: Settings,
        answer_fn: Callable[[str], dict[str, Any]] = answer,
        session: requests.Session | None = None,
        send_session: requests.Session | None = None,
        dialogue_answer_fn: Callable[[str, list[dict[str, str]]], dict[str, Any]] | None = None,
        feedback_fn: Callable[..., Any] | None = None,
    ):
        self.cfg = cfg
        self.answer_fn = answer_fn
        # Штатный обработчик использует диалог; внедрённые тестовые обработчики
        # сохраняют прежнюю сигнатуру answer_fn(question).
        self.dialogue_answer_fn = dialogue_answer_fn or (answer_dialogue if answer_fn is answer else None)
        self.memory = DialogueMemory()  # история по каждому собеседнику, с TTL и лимитами
        # Оценки 👍/👎: штатно учитываются при следующих ответах (assistant.register_feedback),
        # с тестовым answer_fn только записываются в logs/feedback.jsonl каталога cfg.log_dir.
        if feedback_fn is None:
            feedback_fn = register_feedback if answer_fn is answer else self._record_feedback_only
        self.feedback_fn = feedback_fn
        # последние ответы для кнопок оценки: answer_id -> (peer_id, вопрос, ответ, результат)
        self._answers: dict[str, tuple[Any, ...]] = {}
        self._answers_lock = threading.Lock()
        self.started_at = time.monotonic()
        self.stats = {"answers": 0, "latency_ms": 0, "refused": 0, "errors": 0, "cached": 0, "send_failed": 0}
        self._stats_lock = threading.Lock()
        self.keyboards_enabled = True  # выключается, если ВК отклонил клавиатуру
        # requests.Session не потокобезопасна, поэтому у каждого потока своя сессия:
        # poll_http — главный поток (Long Poll, getLongPollServer, ответ «очередь занята»),
        # send_http — рабочий поток (ответы и индикатор «печатает»).
        self.poll_http = session or requests.Session()
        self.send_http = send_session or session or requests.Session()
        self.server = self.key = self.ts = None
        # LLM на CPU обрабатывает запросы по одному; очередь не блокирует опрос ВК.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer")
        self._pending = 0  # вопросов в работе и в очереди
        self._pending_by_peer: dict[Any, int] = {}  # защита от флуда одним пользователем
        self.max_per_peer = MAX_PER_PEER
        self._pending_lock = threading.Lock()
        self.typing_interval = TYPING_INTERVAL
        self.max_queue = MAX_QUEUE
        self.sleep = time.sleep  # подменяется в тестах

    # ---------- VK API ----------
    def api(self, method: str, *, http: requests.Session | None = None, **params: Any) -> Any:
        params.update(access_token=self.cfg.vk_group_token, v=self.cfg.vk_api_version)
        resp = (http or self.poll_http).post(API_URL + method, data=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Неожиданный ответ VK API: {str(data)[:200]}")
        if "error" in data:
            err = data["error"]
            raise VkApiError(int(err.get("error_code", 0)), str(err.get("error_msg", "")))
        return data["response"]

    def refresh_server(self, keep_ts: bool = False) -> None:
        info = self.api("groups.getLongPollServer", group_id=self.cfg.vk_group_id)
        self.server, self.key = info["server"], info["key"]
        if not keep_ts or self.ts is None:
            self.ts = info["ts"]

    def send(
        self,
        peer_id: int,
        text: str,
        *,
        http: requests.Session | None = None,
        keyboard: str | None = None,
    ) -> None:
        parts = split_message(text) or [msg("error")]
        for n, part in enumerate(parts, 1):
            params: dict[str, Any] = {"peer_id": peer_id, "message": part, "random_id": random.randint(1, 2**31 - 1)}
            if keyboard and n == len(parts) and self.keyboards_enabled:  # клавиатура под последней частью
                params["keyboard"] = keyboard
            # Повторяем только текущую часть с тем же random_id.
            retries = 0
            while True:
                try:
                    self.api("messages.send", http=http or self.send_http, **params)
                    break
                except VkApiError as exc:
                    if "keyboard" in params and exc.code in KEYBOARD_ERRORS:
                        log.warning("ВК не принял клавиатуру (%s), отправляю без неё", exc)
                        self.keyboards_enabled = False
                        params.pop("keyboard")
                        continue
                    if exc.code not in RETRYABLE_VK_ERRORS or retries >= 2:
                        raise
                except requests.HTTPError as exc:
                    status = getattr(exc.response, "status_code", None)
                    if status not in (429, 500, 502, 503, 504) or retries >= 2:
                        raise
                except (requests.Timeout, requests.ConnectionError):
                    if retries >= 2:
                        raise
                self.sleep(2 ** retries)
                retries += 1

    def typing(self, peer_id: int) -> None:
        try:
            self.api("messages.setActivity", http=self.send_http, peer_id=peer_id, type="typing")
        except Exception:  # индикатор «печатает» необязателен
            pass

    def _keep_typing(self, peer_id: int, done: threading.Event) -> None:
        """Продлевать «печатает», пока готовится ответ (сам индикатор гаснет через ~5-10 с)."""
        while not done.wait(self.typing_interval):
            self.typing(peer_id)

    # ---------- Обработка ----------
    def _process_queued(self, message: dict[str, Any]) -> None:
        try:
            self.handle_message(message)
        finally:
            peer_id = message.get("peer_id") or message.get("from_id")
            with self._pending_lock:
                self._pending -= 1
                left = self._pending_by_peer.get(peer_id, 1) - 1
                if left > 0:
                    self._pending_by_peer[peer_id] = left
                else:
                    self._pending_by_peer.pop(peer_id, None)

    def _answer_for_peer(self, peer_id: int, text: str) -> dict[str, Any]:
        if self.dialogue_answer_fn is None:
            return self.answer_fn(text)
        history = self.memory.get(peer_id)
        return self.dialogue_answer_fn(text, history)

    def _remember_answer(self, peer_id: int, question: str, reply: str,
                         result: dict[str, Any] | None = None) -> str:
        answer_id = uuid.uuid4().hex[:12]
        with self._answers_lock:
            self._answers[answer_id] = (peer_id, question, reply, result)
            while len(self._answers) > 2000:  # храним только недавние ответы
                self._answers.pop(next(iter(self._answers)))
        return answer_id

    def _record_feedback_only(self, *, peer_id: int, rating: str, question: str | None,
                              result: dict[str, Any] | None, answer_id: str | None = None) -> None:
        feedback.get_store(self.cfg.log_dir).record(
            peer_id=peer_id, rating=rating, question=question,
            answer=(result or {}).get("answer"), answer_id=answer_id,
        )

    def _save_feedback(self, peer_id: int, payload: dict[str, Any]) -> bool:
        """Оценка ответа -> logs/feedback.jsonl и учёт при следующих ответах (src/feedback.py)."""
        with self._answers_lock:
            known = self._answers.get(str(payload.get("id")))
        if not known or known[0] != peer_id:
            return False
        result = dict(known[3]) if len(known) > 3 and known[3] else {"answer": known[2]}
        try:
            self.feedback_fn(
                peer_id=peer_id,
                rating="up" if payload.get("fb") == "up" else "down",
                question=known[1] if known else None,
                result=result,
                answer_id=payload.get("id"),
            )
        except Exception:
            log.exception("Не удалось учесть оценку")
            return False
        return True

    def _command_reply(self, peer_id: int, text: str, payload: dict[str, Any],
                       client: dict[str, Any] | None = None) -> tuple[str, str | None] | None:
        """Ответ на служебную команду (текст, клавиатура) или None, если это обычный вопрос.

        Клавиатура None означает «по умолчанию» (основное меню, если клиент его поддерживает).
        """
        inline = self.keyboards_enabled and bool((client or {}).get("inline_keyboard"))
        if payload.get("fb") in ("up", "down"):
            if not self._save_feedback(peer_id, payload):
                return "Не удалось учесть оценку. Задайте вопрос ещё раз.", None
            return msg("feedback_thanks" if payload["fb"] == "up" else "feedback_sorry"), None
        topic = payload.get("topic")
        if isinstance(topic, str) and topic in TOPICS:
            title, questions = TOPICS[topic]
            text_out = msg("topic_examples", topic=title)
            if not inline:
                text_out += "\n" + "\n".join(f"• {q}" for q in questions)
            return text_out, topic_questions_keyboard(topic) if inline else None
        if TOPICS_RE.match(text):
            if inline:
                return msg("topics"), topics_keyboard()
            lines = [f"{title}: {qs[0]}" for title, qs in TOPICS.values()]
            return msg("topics") + "\n" + "\n".join(lines), None
        if STATS_RE.match(text) and peer_id in self.cfg.admin_ids:
            return self.stats_text(), None
        if RESET_RE.match(text):
            self.memory.reset(peer_id)
            return msg("reset"), None
        if HELP_RE.match(text):
            return msg("help"), None
        return None

    def _count(self, result: dict[str, Any]) -> None:
        with self._stats_lock:
            st = self.stats
            st["answers"] += 1
            st["latency_ms"] += int(result.get("latency_ms") or 0)
            st["refused"] += bool(result.get("refused"))
            st["errors"] += bool(result.get("error"))
            st["cached"] += bool(result.get("cached"))

    def stats_text(self) -> str:
        """Сводка для администратора (/stats): работа с момента запуска и оценки пользователей."""
        with self._stats_lock:
            st = dict(self.stats)
        n = st["answers"]
        uptime = int(time.monotonic() - self.started_at)
        lines = [
            f"Работаю {uptime // 3600} ч {uptime % 3600 // 60} мин, ответов: {n}",
            f"Очередь сейчас: {self._pending}",
            f"Ошибок отправки: {st['send_failed']}",
        ]
        if n:
            lines.append(
                f"Среднее время ответа: {st['latency_ms'] / n / 1000:.1f} с; отказов: {st['refused']}; "
                f"сбоев: {st['errors']}; мгновенных (кэш/👍): {st['cached']}"
            )
        fb = feedback.get_store(self.cfg.log_dir).summary(top=3)
        lines.append(f"Оценки самостоятельных вопросов: 👍 {fb['up']} / 👎 {fb['down']} по {fb['questions']} вопросам")
        if fb["worst"]:
            lines.append("Чаще всего не помогло:")
            lines += [f"• {q} (👍{u} 👎{d})" for q, u, d in fb["worst"]]
        return "\n".join(lines)

    def handle_message(self, message: dict[str, Any]) -> None:
        peer_id = message.get("peer_id") or message.get("from_id")
        if not peer_id:
            return
        text = (message.get("text") or "").strip()
        client = message.get("_client_info") or {}
        main_kb = MAIN_KEYBOARD if client.get("keyboard") else None
        keyboard = None
        delivered_result = None
        try:
            command = self._command_reply(int(peer_id), text, parse_payload(message), client)
            voice = None if text else voice_transcript(message)
            if command is not None:
                reply, keyboard = command[0], command[1] or main_kb
            elif not text and not voice and has_voice(message):
                reply = msg("voice_not_recognized")
            elif not text and not voice and message.get("attachments"):
                reply = msg("non_text_message")
            else:
                if voice:
                    text = voice
                self.typing(peer_id)
                done = threading.Event()
                keeper = threading.Thread(target=self._keep_typing, args=(peer_id, done), daemon=True)
                keeper.start()
                try:
                    result = self._answer_for_peer(int(peer_id), text)
                    reply = format_reply(result)
                    if voice:
                        reply = msg("voice_heard", text=voice) + "\n\n" + reply
                finally:
                    done.set()
                    keeper.join()  # дальше send_http использует только этот поток
                if _GREETING_RE.match(text):
                    keyboard = main_kb
                elif client.get("inline_keyboard") and result.get("retrieved") and not result.get("error"):
                    # Ответ по базе (в том числе отказ): просим оценку кнопками под сообщением.
                    first_url = next((s.get("url") for s in result.get("sources") or [] if s.get("url")), None)
                    keyboard = feedback_keyboard(self._remember_answer(int(peer_id), text, reply, result), first_url)
                delivered_result = result
        except Exception:
            log.exception("Ошибка при формировании ответа")
            reply = msg("error")
        try:
            self.send(peer_id, reply, keyboard=keyboard)
        except Exception:
            with self._stats_lock:
                self.stats["send_failed"] += 1
            log.exception("Не удалось отправить сообщение peer_id=%s", peer_id)
            return
        if delivered_result is not None:
            self._count(delivered_result)
            if self.dialogue_answer_fn and not delivered_result.get("error") and len(text) <= self.cfg.max_question_chars:
                self.memory.add_exchange(int(peer_id), text, str(delivered_result.get("answer") or ""))
        log.info("Ответ отправлен peer_id=%s (%d симв.)", peer_id, len(reply))

    def _notify(self, peer_id: Any, text: str) -> None:
        """Быстрый служебный ответ из главного потока (через его собственную сессию)."""
        if not peer_id:
            return
        try:
            self.send(peer_id, text, http=self.poll_http)
        except Exception:
            log.exception("Не удалось отправить служебное сообщение peer_id=%s", peer_id)

    def process_updates(self, updates: list[dict[str, Any]]) -> None:
        for upd in updates:
            if not isinstance(upd, dict) or upd.get("type") != "message_new":
                continue
            obj = upd.get("object") or {}
            if not isinstance(obj, dict):
                continue
            message = obj.get("message") or {}
            if not isinstance(message, dict) or message.get("out"):
                continue
            # Что умеет клиент пользователя (клавиатуры, inline-кнопки) - нужно при ответе.
            message = {**message, "_client_info": obj.get("client_info") or {}}
            log.info("Получено сообщение (%d симв.)", len(message.get("text") or ""))
            peer_id = message.get("peer_id") or message.get("from_id")
            with self._pending_lock:
                ahead = self._pending
                mine = self._pending_by_peer.get(peer_id, 0)
                accepted = ahead < self.max_queue and mine < self.max_per_peer
                if accepted:
                    self._pending += 1
                    self._pending_by_peer[peer_id] = mine + 1
            if mine >= self.max_per_peer:
                log.warning("От %s уже %d вопросов в очереди, новый отклонён", peer_id, mine)
                self._notify(peer_id, msg("slow_down"))
                continue
            if ahead >= self.max_queue:
                log.warning("Очередь заполнена (%d), вопрос от %s отклонён", ahead, peer_id)
                self._notify(peer_id, msg("busy"))
                continue
            if ahead > 0:
                self._notify(peer_id, msg("queued", position=ahead + 1))
            self.pool.submit(self._process_queued, message)

    def poll_once(self) -> None:
        resp = self.poll_http.get(
            self.server,
            params={"act": "a_check", "key": self.key, "ts": self.ts, "wait": LONGPOLL_WAIT},
            timeout=LONGPOLL_WAIT + 10,
        )
        resp.raise_for_status()
        data = resp.json()  # битый JSON -> ValueError, обрабатывается в run()
        if not isinstance(data, dict):
            raise ValueError(f"Неожиданный ответ Long Poll: {str(data)[:200]}")
        failed = data.get("failed")
        if failed == 1:          # история устарела: берём новый ts
            self.ts = data["ts"]
        elif failed == 2:        # истёк key
            self.refresh_server(keep_ts=True)
        elif failed == 3:        # потеряна информация: всё заново
            self.refresh_server()
        else:
            self.ts = data.get("ts", self.ts)
            self.process_updates(data.get("updates") or [])

    def run(self, should_stop: Callable[[], bool] = lambda: False) -> None:
        backoff = 1
        while not should_stop():
            try:
                if self.server is None:
                    self.refresh_server()
                    log.info("Бот запущен (сообщество %s). Остановка: Ctrl+C", self.cfg.vk_group_id)
                self.poll_once()
                backoff = 1
                continue
            except requests.RequestException as exc:
                # URL Long Poll содержит временный ключ.
                log.warning("Сеть недоступна (%s). Повтор через %d с", type(exc).__name__, backoff)
            except (ValueError, KeyError, TypeError) as exc:
                log.warning("Некорректный ответ сервера ВК (%s: %s). Повтор через %d с",
                            type(exc).__name__, exc, backoff)
            except VkApiError as exc:
                if exc.code not in RETRYABLE_VK_ERRORS:
                    raise  # ошибка настройки (токен, права): перезапуск не поможет
                log.warning("Временная ошибка ВК (%s). Повтор через %d с", exc, backoff)
            self.sleep(backoff)
            backoff = min(backoff * 2, 60)
            try:
                if self.server is not None:
                    self.refresh_server(keep_ts=True)
            except VkApiError as exc:
                if exc.code not in RETRYABLE_VK_ERRORS:
                    raise
            except Exception:
                pass


def check_config(cfg: Settings) -> list[str]:
    problems = []
    if not cfg.vk_group_token:
        problems.append("VK_GROUP_TOKEN пустой: создайте .env по образцу .env.example (docs/vk_setup.md).")
    if cfg.vk_group_id <= 0:
        problems.append("VK_GROUP_ID не задан: укажите числовой ID сообщества без минуса.")
    return problems


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    problems = check_config(settings)
    if problems:
        for p in problems:
            log.error(p)
        return 2
    log.info("Готовлю индекс базы знаний и загружаю модели (%s, %s)...", settings.embedding_model, settings.llm_model)
    try:
        warm_up()
        log.info("Модели готовы")
    except Exception as exc:  # бот всё равно стартует: без моделей ответит сообщением о сбое
        log.warning("Не удалось подготовить модели (%s). Проверьте, что Ollama запущена.", exc)
    bot = VkBot(settings)
    try:
        bot.run()
    except VkApiError as exc:
        log.error("%s. %s", exc, _HINTS.get(exc.code, "См. docs/vk_setup.md."))
        return 1
    except KeyboardInterrupt:
        log.info("Остановлено пользователем")
    finally:
        bot.pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
