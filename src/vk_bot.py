"""VK-бот сообщества на Bots Long Poll API.

Long Poll не требует белого IP и открытых портов: бот сам опрашивает сервер ВК.
Запуск из корня репозитория:

    python -m src.vk_bot

Остановка: Ctrl+C. Настройка сообщества и токена: docs/vk_setup.md.
"""
from __future__ import annotations

import logging
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import requests

from src.assistant import answer, answer_dialogue, warm_up
from src.config import Settings, settings
from src.messages import msg

API_URL = "https://api.vk.com/method/"
VK_MESSAGE_LIMIT = 4096  # максимальная длина одного сообщения ВК
SAFE_CHUNK = 4000        # режем с запасом
LONGPOLL_WAIT = 25       # секунд ожидания событий на сервере ВК
TYPING_INTERVAL = 5      # как часто продлевать «печатает», пока модель думает
MAX_QUEUE = 20           # больше вопросов в очереди не берём, просим написать позже
# Временные ошибки VK API: ждём и повторяем (1 неизвестная, 6 слишком много запросов,
# 9 флуд-контроль, 10 внутренняя ошибка сервера ВК)
RETRYABLE_VK_ERRORS = {1, 6, 9, 10}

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
    return text


class VkBot:
    def __init__(
        self,
        cfg: Settings,
        answer_fn: Callable[[str], dict[str, Any]] = answer,
        session: requests.Session | None = None,
        send_session: requests.Session | None = None,
        dialogue_answer_fn: Callable[[str, list[dict[str, str]]], dict[str, Any]] | None = None,
    ):
        self.cfg = cfg
        self.answer_fn = answer_fn
        # Штатный обработчик использует диалог; внедрённые тестовые обработчики
        # сохраняют прежнюю сигнатуру answer_fn(question).
        self.dialogue_answer_fn = dialogue_answer_fn or (answer_dialogue if answer_fn is answer else None)
        self._history: dict[int, list[dict[str, str]]] = {}
        self._history_lock = threading.Lock()
        self.history_messages = 8  # четыре последних обмена
        # requests.Session не потокобезопасна, поэтому у каждого потока своя сессия:
        # poll_http — главный поток (Long Poll, getLongPollServer, ответ «очередь занята»),
        # send_http — рабочий поток (ответы и индикатор «печатает»).
        self.poll_http = session or requests.Session()
        self.send_http = send_session or session or requests.Session()
        self.server = self.key = self.ts = None
        # LLM на CPU обрабатывает запросы по одному; очередь не блокирует опрос ВК.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer")
        self._pending = 0  # вопросов в работе и в очереди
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

    def send(self, peer_id: int, text: str, *, http: requests.Session | None = None) -> None:
        for part in split_message(text) or [msg("error")]:
            self.api(
                "messages.send",
                http=http or self.send_http,
                peer_id=peer_id,
                message=part,
                random_id=random.randint(1, 2**31 - 1),
            )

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
            with self._pending_lock:
                self._pending -= 1

    def _answer_for_peer(self, peer_id: int, text: str) -> dict[str, Any]:
        if self.dialogue_answer_fn is None:
            return self.answer_fn(text)
        with self._history_lock:
            history = list(self._history.get(peer_id, []))
        result = self.dialogue_answer_fn(text, history)
        with self._history_lock:
            current = self._history.setdefault(peer_id, [])
            current.extend([
                {"role": "user", "content": text[:1500]},
                {"role": "assistant", "content": str(result.get("answer") or "")[:1500]},
            ])
            self._history[peer_id] = current[-self.history_messages:]
        return result

    def handle_message(self, message: dict[str, Any]) -> None:
        peer_id = message.get("peer_id") or message.get("from_id")
        if not peer_id:
            return
        text = (message.get("text") or "").strip()
        try:
            if not text and message.get("attachments"):
                reply = msg("non_text_message")
            else:
                self.typing(peer_id)
                done = threading.Event()
                keeper = threading.Thread(target=self._keep_typing, args=(peer_id, done), daemon=True)
                keeper.start()
                try:
                    reply = format_reply(self._answer_for_peer(int(peer_id), text))
                finally:
                    done.set()
                    keeper.join()  # дальше send_http использует только этот поток
        except Exception:
            log.exception("Ошибка при формировании ответа")
            reply = msg("error")
        try:
            self.send(peer_id, reply)
            log.info("Ответ отправлен peer_id=%s (%d симв.)", peer_id, len(reply))
        except Exception:
            log.exception("Не удалось отправить сообщение peer_id=%s", peer_id)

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
            message = (upd.get("object") or {}).get("message") or {}
            if message.get("out"):
                continue
            log.info("Входящее сообщение от %s: %r", message.get("from_id"), (message.get("text") or "")[:80])
            peer_id = message.get("peer_id") or message.get("from_id")
            with self._pending_lock:
                ahead = self._pending
                if ahead < self.max_queue:
                    self._pending += 1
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
        self.refresh_server()
        log.info("Бот запущен (сообщество %s). Остановка: Ctrl+C", self.cfg.vk_group_id)
        backoff = 1
        while not should_stop():
            try:
                self.poll_once()
                backoff = 1
                continue
            except requests.RequestException as exc:
                log.warning("Сеть недоступна (%s). Повтор через %d с", exc, backoff)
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
